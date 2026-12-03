"""Bundle the built React review player into a local HTML file."""
import argparse
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    built = root / "dist"
    original = (built / "index.html").read_text(encoding="utf-8")
    def javascript(match):
        source = (built / match[1].lstrip("/")).read_text(encoding="utf-8")
        source = re.sub(r"</script", r"<\\/script", source, flags=re.IGNORECASE)
        return "<script type=\"module\">"+source+"</script>"

    def stylesheet(match):
        return "<style>"+(built / match[1].lstrip("/")).read_text(encoding="utf-8")+"</style>"

    result, script_count = re.subn(r'<script type="module"[^>]+src="([^"]+)"></script>', javascript, original)
    result, style_count = re.subn(r'<link rel="stylesheet"[^>]+href="([^"]+)">', stylesheet, result)
    if script_count != 1 or style_count != 1:
        raise RuntimeError("The Vite build did not produce the expected single-entry assets.")
    args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
