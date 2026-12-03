"""Repeatable launcher checks with PowerShell and a loopback protocol fixture."""
import argparse
import base64
import http.server
import json
from pathlib import Path
import subprocess
import tempfile
import threading

PARSER = r"""
$tokens=$null; $errors=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile($args[0],[ref]$tokens,[ref]$errors)
if ($errors.Count) { $errors | Out-String | Write-Error; exit 1 }
$fn=$ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Confirm-Artifact'},$true)
. ([scriptblock]::Create($fn.Extent.Text))
if (-not (Confirm-Artifact $args[1] 3 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')) { exit 2 }
if (Confirm-Artifact $args[1] 3 ('0' * 64)) { exit 3 }
Write-Output 'PowerShell parsed the launcher and accepted/rejected the expected SHA-256 values.'
"""
# Minimal PNG used as protocol input. The fixture does not run inference.
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a/lcAAAAASUVORK5CYII=")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pwsh", default="pwsh")
    args = parser.parse_args()
    launcher = Path(__file__).with_name("Start-FootballVision.ps1").resolve()
    seen = []

    class Service(http.server.BaseHTTPRequestHandler):
        alias = "football-vision-2b"

        def log_message(self, *_):
            pass

        def respond(self, doc):
            body = json.dumps(doc).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assert self.path == "/v1/models"
            self.respond({"data":[{"id":self.alias}]})

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.respond({"choices":[{"message":{"content":"Image fixture received."}}]})

    with tempfile.TemporaryDirectory(prefix="football launcher ") as temp:
        here=Path(temp)
        check=here/"parse.ps1"
        check.write_text(PARSER,encoding="utf-8")
        artifact=here/"check.bin"
        artifact.write_bytes(b"abc")
        powershell=[args.pwsh,"-NoLogo","-NoProfile","-File"]
        subprocess.run([*powershell,str(check),str(launcher),str(artifact)],check=True,timeout=20)
        image=here/"test image.png"
        image.write_bytes(PNG)
        with http.server.ThreadingHTTPServer(("127.0.0.1",0),Service) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            base=[*powershell,str(launcher),"-HomeDirectory",str(here),"-Port",str(server.server_port)]
            try:
                result=subprocess.run([*base,"-LongContext","-ImagePath",str(image)],capture_output=True,text=True,timeout=20)
                assert result.returncode==0,result.stderr
                assert "Image fixture received." in result.stdout
                assert "existing context" in result.stdout
                assert len(seen)==1 and seen[0]["model"]=="football-vision-2b"
                content=seen[0]["messages"][0]["content"]
                assert content[1]["image_url"]["url"]=="data:image/png;base64,"+base64.b64encode(PNG).decode()
                Service.alias="different-service"
                failure=subprocess.run(base,capture_output=True,text=True,timeout=20)
                assert failure.returncode!=0 and "does not advertise" in failure.stderr,failure.stderr
                assert len(seen)==1
                print("Verified same-alias reuse, valid image request, and rejection of an unrelated listener.")
            finally:
                server.shutdown()
                thread.join()


if __name__=="__main__":
    main()
