"""Bundle the built React review player and example media into a local HTML file."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    built = root / "dist"
    original = (built / "index.html").read_text(encoding="utf-8")
    demo = built / "demo"
    data = {"timeline":json.loads((demo / "synthetic.json").read_text(encoding="utf-8")),
            "media":{p.stem:"data:video/mp4;base64,"+b64encode(p.read_bytes()).decode()
                     for p in sorted(demo.glob("*.mp4"))}}
    safe_json = json.dumps(data, ensure_ascii=False, separators=(",",":")).replace("<","\\u003c")

    def javascript(match):
        source = (built / match[1].lstrip("/")).read_text(encoding="utf-8")
        source = re.sub(r"</script", r"<\\/script", source, flags=re.IGNORECASE)
        return "<script>window.footballDemo="+safe_json+";</script>\n<script type=\"module\">"+source+"</script>"

    def stylesheet(match):
        return "<style>"+(built / match[1].lstrip("/")).read_text(encoding="utf-8")+"</style>"

    result, script_count = re.subn(r'<script type="module"[^>]+src="([^"]+)"></script>', javascript, original)
    result, style_count = re.subn(r'<link rel="stylesheet"[^>]+href="([^"]+)">', stylesheet, result)
    if script_count != 1 or style_count != 1:
        raise RuntimeError("The Vite build did not produce the expected single-entry assets.")
    args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
