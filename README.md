# 🎬🎵 MixImage Studio — Unified VDO & AI Subtitle Suite (`mixsub.miximage.shop`)

สตูดิโอครบวงจร 2 ขั้นตอนสำหรับทำ **MV คลื่นเสียงซิ้งเบส** และ **ซับไตเติลเพลง AI ภาษาไทย / ไทย-อังกฤษ (`.SRT` / `.VTT` / ฝังซับลง `.MP4`)** ภายใต้โดเมน **`mixsub.miximage.shop`**

---

## ✨ เวิร์กโฟลว์การทำงาน 2 หน้า (ต่อเนื่องไร้รอยต่อ)

### หน้า 1 — `1. จัดการ VDO & คลื่นเสียง`
- จัดการภาพปก / วิดีโอลูป (`Repeat` / `Ping-Pong`), ความเร็วลูป, ตัดช่วงเริ่มเพลง (`Trim Start`) และความยาวคลิป
- แต่งคลื่นเสียงเรืองแสง 3D / Spectrum, แรงสั่นเบส (`Bass Shake`), 3D Overlay Loop และดึงไฟล์จาก **Google Drive**
- **ส่งต่อไปหน้า 2 ได้ทันที 2 รูปแบบ:**
  1. **ตั้งค่า VDO เสร็จแล้วกด `"ไปหน้า 2: ทำซับต่อ →"`**: ส่งภาพ/VDO + คลื่นเสียง + เสียงเพลงที่ตัดช่วงแล้วเข้าสู่หน้า 2 แบบสด 60fps ทันทีโดยไม่ต้องเรนเดอร์ซ้ำสองรอบ
  2. **เรนเดอร์ `.MP4` ก่อน แล้วกด `"ส่งไฟล์ VDO นี้ไปทำซับไตเติลต่อ (หน้า 2) →"`** ในหน้าต่างส่งออกวิดีโอ: ระบบจะนำไฟล์ `.MP4` ที่เรนเดอร์เสร็จแล้วส่งเข้าหน้า 2 อัตโนมัติ (พร้อมปิดเลเยอร์คลื่นเสียงซ้ำให้อัตโนมัติ)

### หน้า 2 — `2. ทำซับไตเติล & ฝังซับ`
- **🤖 แท็บ 1 — ซิงค์ซับ AI (Suno Sheet / แกะเนื้อร้องอัตโนมัติ)**
  - วางใบงาน **Suno Prompt Sheet** เต็มรูปแบบ (`*ชื่อเพลง`, `*สไตร์`, `*เนกทีป`, `*เนื้อเพลง`, `[Verse]`, `(ร้องเบาๆ)`, `~~~`) หรืออัปโหลด `.txt` — ระบบล้างหัวข้อและแท็กให้ทันทีใน 0 วินาที พร้อมช่องแก้ไขคำก่อนซิงค์
  - แยกเสียงร้องด้วย **Demucs (`htdemucs --two-stems=vocals`)** ใน Subprocess แยกอิสระ (คืน VRAM 100%) + ซิงค์คำร้องด้วย **Faster-Whisper (`large-v3-turbo`) + Stable-TS** + ตัดคำภาษาไทย **PyThaiNLP (`newmm`)** ไม่ฉีกคำกลางคัน
  - รองรับทั้ง **Pop / Ballad (1 บรรทัด • ~15–38 ตัวอักษร)** และ **Rap / Fast Bars (2 บรรทัดสมดุล • ~38–44 ตัวอักษร/บรรทัด)**
- **✏️ แท็บ 2 — แก้ไขท่อนซับ & ดาวน์โหลด `.SRT` / `.VTT`**
  - คลิก **`▶`** เพื่อกระโดดฟังท่อนนั้นบนจอ MV ซ้ายมือทันที, ขยับเวลาทั้งเพลง `±100ms`, แก้คำ/เวลาแบบเรียลไทม์ และดาวน์โหลดไฟล์ `.SRT` / `.VTT` ชื่อตรงกับไฟล์เพลง/VDO ต้นฉบับ
- **🎨 แท็บ 3 — ดีไซน์ฝังซับ (Burn-in) & เรนเดอร์ `.MP4`**
  - รองรับทั้ง **เพลงไทย 1 ไฟล์** และ **เพลงสากล + คำแปลไทย 2 ไฟล์**
  - ปรับสไตล์ (`Cinema Clean`, `Warm Translation`, `Glass Pill`, `Soft Neon`), ฟอนต์ (`Noto Sans Thai`, `Prompt`, `Kanit`), ตำแหน่ง, ขนาด, สี และกดเรนเดอร์ `.MP4` พร้อมฝังซับได้ทันที

---

## ⚡ Colab GPU ลิงก์เดียวจบทั้ง VDO และ ซับ AI!

โน้ตบุ๊ก `web/colab/MixImage_Studio_Colab_GPU.ipynb` (ดาวน์โหลดได้จากปุ่ม **`ดาวน์โหลด .ipynb`** ทั้งในหน้า 1 และหน้า 2) รวมเซิร์ฟเวอร์ทั้ง **เรนเดอร์คลื่นเสียง 3D (`h264_nvenc`)** และ **AI ซิงค์ซับไตเติล (`Demucs` + `Faster-Whisper` + `PyThaiNLP`)** ไว้ใน **เซลล์ที่ 1 เซลล์เดียว**:
- รันเซลล์เดียว ได้ลิงก์ `https://xxxx.trycloudflare.com` เพียงลิงก์เดียว ใช้ร่วมกันได้ทั้งหน้า 1 และหน้า 2 ทันที!
- หากไม่ได้เปิด Colab สามารถสลับเป็นโหมด **`บนเครื่อง`** (WebCodecs ในเบราว์เซอร์สำหรับเรนเดอร์ VDO + `start_local_server.bat` สำหรับ AI ซิงค์ซับบนเครื่อง) ได้ไร้รอยต่อ

---

## 🚀 วิธีรันและวิธี Deploy ขึ้น `mixsub.miximage.shop`

### 1. รันใช้งานบนเครื่อง (ครบทั้งหน้าเว็บ + Local AI Server)
ดับเบิลคลิก `start_local_server.bat` หรือรัน:
```powershell
.\.venv\Scripts\python.exe server.py --host 127.0.0.1 --port 8000 --device auto
```
แล้วเปิด **`http://127.0.0.1:8000`**

### 2. Deploy ขึ้นโดเมน `mixsub.miximage.shop` (GitHub Pages / Cloudflare Pages)
- ไฟล์ `CNAME` ถูกตั้งค่าเป็น **`mixsub.miximage.shop`** เรียบร้อยแล้วทั้งที่ `web/public/CNAME` และ `web/dist/CNAME` (พร้อม `.github/workflows/deploy-pages.yml`)
- บน DNS (เช่น Namecheap) เพิ่ม Record:
  - `CNAME` | Host: **`mixsub`** | Value: **`<YOUR_GITHUB_USERNAME>.github.io`** (หรือปลายทาง Cloudflare Pages)
- บน GitHub Repo → `Settings` → `Pages` → Custom domain: **`mixsub.miximage.shop`** → ติ๊ก `Enforce HTTPS`

---

## 🧪 การรันชุดทดสอบอัตโนมัติ
```powershell
# ทดสอบ Backend Python + FastAPI + Colab Bundle (32 tests)
.\.venv\Scripts\python.exe -m pytest

# ทดสอบ Frontend Engine + Colab Bridge + Subtitle Burn-in (41 tests)
cd web
npm test
npm run build
```
