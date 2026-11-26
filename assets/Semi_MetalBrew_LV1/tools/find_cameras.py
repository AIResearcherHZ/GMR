import json

from model_data import sensor_frames

if __name__ == "__main__":
    cameras, _ = sensor_frames()
    print(json.dumps(cameras, ensure_ascii=False, indent=2))
