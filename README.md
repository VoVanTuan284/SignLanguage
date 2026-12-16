# Vietnamese Sign Language Recognition (VSLR)

Đồ án môn **Pattern Recognition** — Nghiên cứu, phân tích và so sánh các kiến trúc mô hình nhận diện toàn bộ bộ dữ liệu Ngôn ngữ Ký hiệu Tiếng Việt (`4.362` video, `3.315` nhãn), triển khai với **FastAPI** + **React (Vite + TypeScript + Tailwind CSS)**.

## 1. Khởi chạy nhanh bằng Docker (Khuyên dùng — không cần cài Node.js)

```powershell
docker compose up --build
```
- **Giao diện Web (React + Nginx):** http://localhost:3000
- **FastAPI Swagger Docs:** http://localhost:8000/docs

## 2. Khởi chạy Dev Mode ở Local

```powershell
# Terminal 1: Backend FastAPI
.venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8000

# Terminal 2: Frontend React
cd frontend
npm install
npm run dev
```
Truy cập **http://localhost:5173**.

## 3. Kiểm thử Backend & Pipeline
```powershell
.venv\Scripts\python.exe -m pytest -v
```
