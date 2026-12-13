import subprocess
import json
from pathlib import Path

daisee_sample = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE\DataSet\Train\110001\1100011002\1100011002.avi")

try:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(daisee_sample)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        data = json.loads(res.stdout)
        print("DAiSEE sample streams:")
        for s in data.get("streams", []):
            print(f"  Type: {s.get('codec_type')}, Codec: {s.get('codec_name')}, Channels: {s.get('channels')}")
    else:
        print("ffprobe failed")
except Exception as e:
    print("ffprobe error:", e)

# Also check with av if installed or other tools
for pkg in ["av", "torchaudio", "librosa", "soundfile"]:
    try:
        __import__(pkg)
        print(f"{pkg} is installed")
    except ImportError:
        print(f"{pkg} is NOT installed")
