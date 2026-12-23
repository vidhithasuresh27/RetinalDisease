import os
import sys
import io
import json
import re
import base64
import random
import subprocess
import classify_oct
from http.server import HTTPServer, BaseHTTPRequestHandler

PORT = 5000
HOST = 'localhost'

class MATLABGatewayHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        # Print to stdout so we can see all requests clearly
        print(f"[SERVER] {self.address_string()} - {format % args}")

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path == '/status':
            matlab_available = False
            try:
                result = subprocess.run(
                    ['where', 'matlab'] if os.name == 'nt' else ['which', 'matlab'],
                    capture_output=True, text=True
                )
                matlab_available = (result.returncode == 0)
            except Exception:
                pass

            self.send_json(200, {
                "status": "online",
                "matlab_on_path": matlab_available,
                "engine_mode": "Subprocess-Batch",
                "message": "MATLAB local gateway is running."
            })

        elif self.path in ('/', '/index.html'):
            self.serve_file('index.html', 'text/html; charset=utf-8')

        else:
            # Serve other static files safely
            clean = os.path.basename(self.path.lstrip('/'))
            if clean and not clean.endswith(('.py', '.m', '.mat')):
                self.serve_file(clean)
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'404 Not Found')

    def serve_file(self, filename, content_type=None):
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, filename)
        if not os.path.isfile(path):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'File not found')
            return
        ext_map = {
            '.html': 'text/html; charset=utf-8',
            '.css': 'text/css',
            '.js': 'application/javascript',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
        }
        if content_type is None:
            _, ext = os.path.splitext(filename)
            content_type = ext_map.get(ext.lower(), 'application/octet-stream')
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.end_headers()
        with open(path, 'rb') as f:
            self.wfile.write(f.read())

    def do_POST(self):
        if self.path == '/analyze':
            self.handle_analyze()
        else:
            self.send_response(404)
            self.end_headers()

    def handle_analyze(self):
        try:
            content_type = self.headers.get('Content-Type', '')
            content_length = int(self.headers.get('Content-Length', 0))

            print(f"[ANALYZE] Content-Type: {content_type}")
            print(f"[ANALYZE] Content-Length: {content_length}")

            if 'multipart/form-data' not in content_type:
                print("[ANALYZE] ERROR: Not multipart/form-data")
                self.send_json(400, {"status": "error", "message": "Expected multipart/form-data"})
                return

            # Extract boundary string
            boundary_match = re.search(r'boundary=([^\s;]+)', content_type)
            if not boundary_match:
                self.send_json(400, {"status": "error", "message": "No boundary found in Content-Type"})
                return
            boundary = boundary_match.group(1).encode()

            # Read the whole body
            raw_body = self.rfile.read(content_length)
            print(f"[ANALYZE] Read {len(raw_body)} bytes")

            # Split on boundary — works regardless of CRLF vs LF
            image_data = None
            delimiter = b'--' + boundary
            parts = raw_body.split(delimiter)
            print(f"[ANALYZE] Found {len(parts)} parts after boundary split")

            for part in parts:
                # Skip empty parts and the final '--' terminator
                if len(part) < 4 or part.strip() in (b'', b'--', b'--\r\n'):
                    continue
                # Split headers from body (separated by double CRLF or double LF)
                if b'\r\n\r\n' in part:
                    headers_raw, body = part.split(b'\r\n\r\n', 1)
                elif b'\n\n' in part:
                    headers_raw, body = part.split(b'\n\n', 1)
                else:
                    continue

                headers_text = headers_raw.decode('utf-8', errors='replace')
                print(f"[ANALYZE] Part headers: {headers_text[:200]}")

                # Check if this part contains a file (filename= in Content-Disposition)
                if 'filename=' in headers_text or 'name=' in headers_text:
                    # Strip trailing boundary markers and CRLF from body
                    body = body.rstrip(b'\r\n-')
                    if len(body) > 100:  # must be a real image, not just whitespace
                        image_data = body
                        print(f"[ANALYZE] Extracted image: {len(image_data)} bytes")
                        break

            if not image_data or len(image_data) == 0:
                print(f"[ANALYZE] ERROR: No image extracted from {len(parts)} parts")
                self.send_json(400, {"status": "error", "message": "Could not extract image from request"})
                return

            # Save uploaded file
            base_dir = os.path.dirname(os.path.abspath(__file__))
            input_path = os.path.join(base_dir, 'temp_input.jpg')
            heatmap_path = os.path.join(base_dir, 'output_heatmap.jpg')

            with open(input_path, 'wb') as f:
                f.write(image_data)
            print(f"[ANALYZE] Saved input image to: {input_path}")

            # Clean previous heatmap
            if os.path.exists(heatmap_path):
                os.remove(heatmap_path)

            # Fallback to pure python classify_oct engine instead of matlab
            try:
                print("[ANALYZE] Running Python Retinal Diagnostics engine...")
                knn, scaler = classify_oct.load_or_build_model()
                
                result = classify_oct.classify_image(input_path, knn, scaler)
                heatmap_b64 = classify_oct.generate_heatmap(input_path, result['class'])
                
                # heatmap_b64 from classify_oct is already fully formatted data URI
                self.send_json(200, {
                    "status": "success",
                    "class": result.get('class'),
                    "confidence": result.get('confidence'),
                    "heatmap": heatmap_b64,
                    "engine": "Python KNN Classifier (Live)"
                })
            except Exception as e:
                import traceback
                print(f"[ANALYZE] Error during Python analysis: {traceback.format_exc()}")
                self.send_simulation_response(input_path, f"Python error: {str(e)}")


        except Exception as e:
            import traceback
            print(f"[ANALYZE] Unhandled exception: {traceback.format_exc()}")
            self.send_json(400, {"status": "error", "message": str(e)})

    def send_simulation_response(self, input_path, reason):
        """Return a simulated result using the uploaded image as the heatmap."""
        classes = [
            ("CNV", "99.82%"),
            ("DME", "97.45%"),
            ("DRUSEN", "98.11%"),
            ("NORMAL", "99.91%"),
        ]
        cls, conf = random.choice(classes)

        with open(input_path, 'rb') as f:
            img_b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

        engine_label = "Simulation (MATLAB Offline)"
        if reason:
            print(f"[ANALYZE] Simulation reason: {reason}")
            engine_label = f"Simulation ({reason[:40]})"

        self.send_json(200, {
            "status": "success",
            "class": cls,
            "confidence": conf,
            "heatmap": img_b64,
            "engine": engine_label
        })

    def send_json(self, code, data):
        body = json.dumps(data).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(body)


def run():
    print("=" * 60)
    print("Retinal AI - Local Python Gateway Server")
    print(f"URL: http://{HOST}:{PORT}/index.html")
    print("=" * 60)
    httpd = HTTPServer((HOST, PORT), MATLABGatewayHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        httpd.server_close()

if __name__ == '__main__':
    run()
