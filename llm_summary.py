import torch
import re
import json
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM

# =================================================
# CONFIG
# =================================================

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(level=logging.INFO)

print("Loading LLM model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map="auto"
)

# =================================================
# LLM CALL
# =================================================

def run_llm(prompt, max_tokens=400):

    messages = [
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_tokens,
            temperature=0.2,
            repetition_penalty=1.1,
            do_sample=False
        )

    generated = outputs[0][inputs.shape[-1]:]

    return tokenizer.decode(generated, skip_special_tokens=True)

# =================================================
# CLEAN TRANSCRIPT
# =================================================

def clean_transcript(lines):

    cleaned = []

    for line in lines:

        line = line.strip()

        line = re.sub(r"\b(uh|um|ờ|à)\b", "", line)
        line = re.sub(r"\s+", " ", line)

        if len(line) > 3:
            cleaned.append(line)

    return "\n".join(cleaned)

# =================================================
# DETECT TYPE
# =================================================

def detect_transcript_structure(text):

    speaker_patterns = len(re.findall(r"\b[A-Z][a-z]+:", text))
    speaker_id_patterns = len(re.findall(r"SPEAKER_\d+:", text))

    return speaker_patterns + speaker_id_patterns > 5


def dialogue_density(text):

    sentences = re.split(r"[.!?]", text)
    short = [s for s in sentences if len(s.split()) < 8]

    return len(short) / max(len(sentences), 1)


def detect_content_type(text):

    if not detect_transcript_structure(text):
        return "general"

    if dialogue_density(text) < 0.2:
        return "general"

    return "meeting"

# =================================================
# CHUNKING
# =================================================

def split_token_chunks(text, max_tokens=700, overlap=150):

    tokens = tokenizer.encode(text)

    chunks = []
    start = 0

    while start < len(tokens):

        end = start + max_tokens
        chunk_tokens = tokens[start:end]

        chunk = tokenizer.decode(chunk_tokens)
        chunks.append(chunk)

        start += max_tokens - overlap

    return chunks

# =================================================
# PROMPTS
# =================================================

def meeting_prompt(chunk):

    return f"""
Bạn là một Business Analyst chuyên nghiệp.

Nhiệm vụ của bạn là phân tích nội dung cuộc họp và tạo một báo cáo rõ ràng, có cấu trúc tốt.

QUAN TRỌNG:
- Sử dụng CÙNG NGÔN NGỮ với transcript
- KHÔNG dịch nội dung
- KHÔNG tự thêm hoặc suy đoán thông tin
- Chỉ tập trung vào thông tin có trong transcript

ĐỊNH DẠNG OUTPUT (Markdown):

# 🧾 BÁO CÁO CUỘC HỌP

## **1. Chủ đề chính**
- ...

## **2. Thông tin chính**
- **...**: ...
- **...**: ...
(3–8 gạch đầu dòng, mỗi ý phải có phần in đậm thể hiện ý chính)

## **3. Quyết định**
- **...**
- **...**

## **4. Hành động cần thực hiện**
- **Việc**: ...
  - Người phụ trách: ...
  - Thời hạn: ...
- ...

## **5. Mốc thời gian / Deadline**
- ...

YÊU CẦU:
- Trình bày rõ ràng bằng gạch đầu dòng
- In đậm các ý chính bằng **bold**
- Viết ngắn gọn nhưng đầy đủ ý
- Nếu thiếu thông tin, ghi "Chưa xác định"

Transcript:
{chunk}
"""


def general_prompt(chunk):

    return f"""
Bạn là một chuyên gia phân tích nội dung.

Hãy tạo báo cáo nội dung rõ ràng, dễ hiểu.

YÊU CẦU:
- Giữ nguyên ngôn ngữ
- Không thêm thông tin
- Viết ngắn gọn, súc tích

FORMAT:

# 📄 BÁO CÁO NỘI DUNG

## **1. Chủ đề chính**
- ...

## **2. Các ý chính**
- **...**: ...
- **...**: ...
(3–6 ý)

## **3. Tóm tắt**
- ...

Nội dung:
{chunk}
"""

# =================================================
# PROCESS CHUNK
# =================================================

def process_chunk(chunk, content_type):

    if content_type == "meeting":
        return run_llm(meeting_prompt(chunk))

    else:
        return run_llm(general_prompt(chunk))

# =================================================
# MERGE
# =================================================

def merge_results(results, content_type):

    return "\n\n".join(results)

# =================================================
# FINAL SYNTHESIS
# =================================================

def synthesize_report(data, content_type):

    if content_type == "meeting":

        prompt = f"""
Bạn là một Business Analyst.

Dưới đây là nhiều bản báo cáo cuộc họp được tạo từ các phần nhỏ.

Nhiệm vụ:
- Gộp lại thành MỘT báo cáo hoàn chỉnh
- Loại bỏ trùng lặp
- Giữ nội dung quan trọng nhất
- Viết lại mạch lạc, chuyên nghiệp

YÊU CẦU:
- Giữ format Markdown
- Có đầy đủ các mục:
  1. Chủ đề chính
  2. Thông tin chính
  3. Quyết định
  4. Hành động
  5. Deadline

Dữ liệu:
{data}
"""

    else:

        prompt = f"""
Bạn là chuyên gia tổng hợp nội dung.

Gộp các báo cáo sau thành 1 báo cáo hoàn chỉnh:
- Loại bỏ trùng lặp
- Viết lại rõ ràng
- Giữ format Markdown

{data}
"""

    return run_llm(prompt, 500)

# =================================================
# CLEAN MARKDOWN
# =================================================

def clean_markdown(text):
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# =================================================
# MAIN
# =================================================

def summarize_transcript(lines):

    cleaned = clean_transcript(lines)

    logging.info("Detecting content type")
    content_type = detect_content_type(cleaned)

    logging.info(f"Type: {content_type}")

    chunks = split_token_chunks(cleaned)

    logging.info(f"{len(chunks)} chunks")

    results = []

    for i, chunk in enumerate(chunks):

        logging.info(f"Chunk {i}")
        results.append(process_chunk(chunk, content_type))

    merged = merge_results(results, content_type)

    final = synthesize_report(merged, content_type)

    return clean_markdown(final)