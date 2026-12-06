"""Test auto-calibration endpoint with a frame from Veo footage."""
import av
import base64
import json
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8010"

# Extract a frame from Veo footage
print("=" * 70)
print("WORKFLOW 2: Auto-calibration from Veo frame")
print("=" * 70)

container = av.open("data/veo/community-20240720.mp4")
stream = container.streams.video[0]

# Try several frames to find one with visible pitch lines
frame_idx = 0
for frame in container.decode(stream):
    if frame_idx % 30 == 0:  # Every 30th frame
        arr = frame.reformat(
            width=round(stream.codec_context.width * 0.667),
            height=round(stream.codec_context.height * 0.667),
            format="bgr24"
        ).to_ndarray()
        
        # Encode as JPEG
        import cv2
        _, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buf).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64}"
        
        payload = {
            "image": data_url,
            "pitch": [105, 68]
        }
        
        req = urllib.request.Request(
            BASE + "/api/calibration/suggest",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode())
                print(f"\nFrame {frame_idx}:")
                print(f"  Method: {result.get('method')}")
                print(f"  Confidence: {result.get('confidence')}")
                print(f"  Corners: {result.get('corners')}")
                if result.get('warnings'):
                    print(f"  Warnings: {result.get('warnings')}")
                if result.get('confidence', 0) >= 0.4:
                    print("  -> Good enough calibration found!")
                    break
        except urllib.error.HTTPError as e:
            print(f"\nFrame {frame_idx}: HTTP {e.code}")
        except Exception as e:
            print(f"\nFrame {frame_idx}: Error {e}")
    
    frame_idx += 1
    if frame_idx > 300:
        break

container.close()
print("\nWorkflow 2 complete.")
