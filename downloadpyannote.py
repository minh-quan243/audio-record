import os
import yaml
from dotenv import load_dotenv
from huggingface_hub import snapshot_download

# Token được đọc từ file .env nằm NGOÀI thư mục code (không bao giờ bị push lên GitHub).
# Có thể đổi vị trí file bằng biến môi trường ENV_FILE.
ENV_FILE = os.getenv("ENV_FILE", r"D:\Quân\secretudio-record\.env")
load_dotenv(ENV_FILE)

TOKEN = os.getenv("HF_TOKEN")
if not TOKEN:
    raise SystemExit(f"❌ Không tìm thấy HF_TOKEN. Hãy tạo file {ENV_FILE} với dòng: HF_TOKEN=hf_xxx")

# Thư mục local mà bạn muốn lưu mô hình (giống phowhisper_local_model)
BASE_DIR = "pyannote_local_model"

print("1. Đang tải bộ phận 'Cắt mảng âm thanh' (Segmentation) về máy...")
snapshot_download(
    repo_id="pyannote/segmentation-3.0", 
    token=TOKEN, 
    local_dir=os.path.join(BASE_DIR, "segmentation-3.0")
)

print("2. Đang tải bộ phận 'Nhận diện vân tay giọng nói' (Embedding) về máy...")
snapshot_download(
    repo_id="pyannote/wespeaker-voxceleb-resnet34-LM", 
    token=TOKEN, 
    local_dir=os.path.join(BASE_DIR, "wespeaker")
)

print("3. Đang tải PLDA (bộ phân cụm speaker)...")

snapshot_download(
    repo_id="pyannote/speaker-diarization-community-1",
    token=TOKEN,
    allow_patterns="plda/*",
    local_dir=os.path.join(BASE_DIR, "plda")
)

print("4. Đang dệt file cấu hình (config.yaml) Offline...")
# Tạo một file cấu hình ép con AI phải đọc dữ liệu từ ổ cứng (local) thay vì lên mạng
config_data = {
    "pipeline": {
        "name": "pyannote.audio.pipelines.SpeakerDiarization",
        "params": {
            "segmentation": f"{BASE_DIR}/segmentation-3.0",
            "embedding": f"{BASE_DIR}/wespeaker",
            "plda": f"{BASE_DIR}/plda",

            "segmentation_batch_size": 32,
            "embedding_batch_size": 32,
            "embedding_exclude_overlap": True
        }
    },
    "params": {
        "clustering": {
            "method": "centroid",
            "min_cluster_size": 12,
            "threshold": 0.7045654963945799
        },
        "segmentation": {
            "min_duration_off": 0.0
        }
    }
}

with open(os.path.join(BASE_DIR, "config.yaml"), "w") as f:
    yaml.dump(config_data, f)

print(f"\n✅ THÀNH CÔNG! Toàn bộ não bộ AI đã nằm gọn trong thư mục '{BASE_DIR}'.")
print("Bây giờ bạn có thể rút dây mạng, xóa file này và VỨT BỎ TOKEN được rồi!")