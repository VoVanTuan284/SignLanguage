import { useEffect, useState } from "react";
import {
  ArrowDown,
  BrainCircuit,
  Code2,
  Database,
  ExternalLink,
  Github,
  Hand,
  Layers,
  Mail,
  Menu,
  Moon,
  ScanFace,
  Sparkles,
  Sun,
  Video,
  X,
} from "lucide-react";
import { fetchHealth } from "./api";
import { BenchmarkPage } from "./components/BenchmarkPage";
import { CountUp } from "./components/CountUp";
import { ScrollReveal } from "./components/ScrollReveal";
import { StudioPage } from "./components/StudioPage";

const NAV_SECTIONS = [
  { id: "intro", label: "Giới thiệu" },
  { id: "dataset", label: "Dữ liệu" },
  { id: "extraction", label: "Trích xuất" },
  { id: "models", label: "Mô hình" },
  { id: "demo", label: "Demo" },
  { id: "contact", label: "Liên hệ" },
] as const;

export function App() {
  const [dark, setDark] = useState<boolean>(() => localStorage.getItem("vslr-theme") === "dark");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [apiOnline, setApiOnline] = useState(false);
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [activeSection, setActiveSection] = useState<string>("intro");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("vslr-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    let active = true;
    const pollHealth = async () => {
      try {
        const res = await fetchHealth();
        if (active) {
          setApiOnline(res.status === "ok");
          setAvailableModels(res.available_models || []);
        }
      } catch {
        if (active) setApiOnline(false);
      }
    };
    pollHealth();
    const timer = setInterval(pollHealth, 10000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setActiveSection(entry.target.id);
          }
        }
      },
      { rootMargin: "-25% 0px -60% 0px" }
    );
    NAV_SECTIONS.forEach(({ id }) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, []);

  const scrollToSection = (id: string) => {
    setActiveSection(id);
    setMobileMenuOpen(false);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors duration-200 dark:bg-slate-950 dark:text-slate-100">
      {/* Sticky Single-Page Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-800 dark:bg-slate-950/85">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <a
            href="#intro"
            onClick={(e) => {
              e.preventDefault();
              scrollToSection("intro");
            }}
            className="flex items-center gap-3"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-cyan-500 text-white shadow-sm">
              <Hand className="h-5 w-5" />
            </div>
            <div>
              <div className="text-base font-bold leading-tight">VSLR Studio</div>
              <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Pattern Recognition · 3,315 Classes
              </div>
            </div>
          </a>

          {/* Desktop Anchor Links */}
          <nav className="hidden items-center gap-1 lg:flex">
            {NAV_SECTIONS.map(({ id, label }) => (
              <a
                key={id}
                href={`#${id}`}
                onClick={(e) => {
                  e.preventDefault();
                  scrollToSection(id);
                }}
                className={`rounded-xl px-3 py-2 text-sm font-semibold transition ${
                  activeSection === id
                    ? "bg-blue-600 text-white dark:bg-cyan-500 dark:text-slate-950"
                    : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                }`}
              >
                {label}
              </a>
            ))}
          </nav>

          {/* Status + Theme Toggle + Mobile Menu */}
          <div className="flex items-center gap-2">
            <span
              className={`hidden items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold sm:inline-flex ${
                apiOnline
                  ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                  : "bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${apiOnline ? "bg-emerald-500" : "bg-rose-500"}`}
              />
              {apiOnline ? "API Online" : "API Offline"}
            </span>

            <button
              type="button"
              aria-label="Chuyển đổi Dark/Light Mode"
              onClick={() => setDark((d) => !d)}
              className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-amber-300 dark:hover:bg-slate-700"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            <button
              type="button"
              aria-label="Mở menu điều hướng"
              onClick={() => setMobileMenuOpen((o) => !o)}
              className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 lg:hidden dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Anchor Drawer */}
        {mobileMenuOpen && (
          <div className="grid grid-cols-2 gap-1.5 border-t border-slate-200 px-4 py-3 lg:hidden dark:border-slate-800">
            {NAV_SECTIONS.map(({ id, label }) => (
              <a
                key={id}
                href={`#${id}`}
                onClick={(e) => {
                  e.preventDefault();
                  scrollToSection(id);
                }}
                className={`rounded-xl px-3 py-2.5 text-center text-sm font-semibold ${
                  activeSection === id
                    ? "bg-blue-600 text-white dark:bg-cyan-500 dark:text-slate-950"
                    : "bg-slate-100/70 text-slate-700 dark:bg-slate-800/70 dark:text-slate-300"
                }`}
              >
                {label}
              </a>
            ))}
          </div>
        )}
      </header>

      <main className="mx-auto max-w-7xl space-y-16 px-4 py-8 sm:px-6">
        {/* 1. GIỚI THIỆU CHUNG VỀ DỰ ÁN */}
        <section id="intro" className="scroll-mt-24 animate-fade-up">
          <div className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-blue-900 via-blue-700 to-cyan-600 p-7 text-white shadow-lg sm:p-10">
            <div className="inline-flex items-center gap-2 rounded-full border border-white/25 bg-white/15 px-3.5 py-1 font-mono text-xs font-semibold">
              <Sparkles className="h-3.5 w-3.5" />
              ĐỒ ÁN PATTERN RECOGNITION · VIETNAMESE SIGN LANGUAGE
            </div>
            <h1 className="mt-4 max-w-3xl text-3xl font-bold leading-tight sm:text-4xl">
              Hệ thống Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-relaxed text-blue-100 sm:text-base">
              Nghiên cứu, phân tích và so sánh hiệu năng giữa các thế hệ kiến trúc mô hình (Classical ML,
              Sequence RNN, Transformer) trên bộ từ vựng <strong className="text-white">3.315 nhãn</strong>,
              đồng thời triển khai thành ứng dụng Web nhận diện qua Ảnh, Video và Realtime Webcam.
            </p>

            <div className="mt-6 flex flex-wrap gap-3">
              <button
                type="button"
                onClick={() => scrollToSection("demo")}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-xl bg-white px-5 py-2.5 text-sm font-bold text-blue-800 shadow transition hover:bg-blue-50"
              >
                <Video className="h-4 w-4" />
                Trải nghiệm Demo ngay
              </button>
              <button
                type="button"
                onClick={() => scrollToSection("models")}
                className="inline-flex min-h-[44px] items-center gap-2 rounded-xl border border-white/30 bg-white/10 px-5 py-2.5 text-sm font-semibold text-white backdrop-blur transition hover:bg-white/20"
              >
                Xem kết quả mô hình
                <ArrowDown className="h-4 w-4" />
              </button>
            </div>

            <ScrollReveal>
              {(replayKey) => (
                <div className="mt-8 grid grid-cols-2 gap-4 border-t border-white/20 pt-6 sm:grid-cols-4">
                  <div>
                    <div className="font-mono text-2xl font-bold sm:text-3xl">
                      <CountUp value={3315} decimals={0} triggerKey={replayKey} />
                    </div>
                    <div className="text-xs text-blue-100">Nhãn từ vựng VSL</div>
                  </div>
                  <div>
                    <div className="font-mono text-2xl font-bold sm:text-3xl">
                      <CountUp value={4362} decimals={0} triggerKey={replayKey} />
                    </div>
                    <div className="text-xs text-blue-100">Video gốc 1280×720</div>
                  </div>
                  <div>
                    <div className="font-mono text-2xl font-bold sm:text-3xl">
                      <CountUp value={249} decimals={0} triggerKey={replayKey} />
                    </div>
                    <div className="text-xs text-blue-100">Chiều đặc trưng / frame</div>
                  </div>
                  <div>
                    <div className="font-mono text-2xl font-bold sm:text-3xl">
                      <CountUp value={5} decimals={0} triggerKey={replayKey} />
                    </div>
                    <div className="text-xs text-blue-100">Kiến trúc đối chiếu</div>
                  </div>
                </div>
              )}
            </ScrollReveal>
          </div>
        </section>

        {/* 2. NGUỒN DỮ LIỆU SỬ DỤNG */}
        <section id="dataset" className="scroll-mt-24 space-y-5">
          <ScrollReveal>
            <div>
              <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-blue-600 dark:text-cyan-400">
                <Database className="h-4 w-4" /> 02 · Nguồn dữ liệu
              </div>
              <h2 className="mt-1 text-2xl font-bold">Bộ dữ liệu VSL & Thách thức Ít mẫu</h2>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-5 md:grid-cols-3">
            <div className="glass-card p-5">
              <h3 className="text-base font-bold text-blue-700 dark:text-cyan-400">
                VSL - Vietnamese Sign Languages
              </h3>
              <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
                Nguồn Kaggle (<code>aresusayhi/vsl-vietnamese-sign-languages</code>) thu thập từ cổng thông tin
                giáo dục người khuyết tật QIPEDC, gồm <strong>4.362 video MP4</strong> chuẩn HD (<code>1280×720</code>,{" "}
                <code>29.97 fps</code>, trung vị <code>114</code> frames).
              </p>
            </div>

            <div className="glass-card p-5">
              <h3 className="text-base font-bold text-emerald-700 dark:text-emerald-400">
                Đa vùng miền & Bài toán One-shot
              </h3>
              <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
                Gồm <strong>3.315 nhãn</strong> (trung bình 1.31 video/nhãn). Các nhãn có 3 video đại diện cho
                3 phương ngữ <strong>Bắc – Trung – Nam</strong> có hình thái động tác khác nhau, tạo ra độ khó cao
                cho khả năng tổng quát hóa.
              </p>
            </div>

            <div className="glass-card p-5">
              <h3 className="text-base font-bold text-amber-600 dark:text-amber-400">
                Làm giàu dữ liệu (Landmark Augmentation)
              </h3>
              <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
                Tập Train được tách trước khi augment để tránh rò rỉ dữ liệu. Mỗi video train sinh thêm{" "}
                <strong>5 biến thể</strong> qua xoay trục Z (<code>±15°</code>), nhiễu Gaussian (<code>σ=0.015</code>)
                và biến thiên tốc độ (<code>0.85x–1.15x</code>).
              </p>
            </div>
          </div>
          </ScrollReveal>
        </section>

        {/* 3. CÁCH THỨC TRÍCH XUẤT MẪU */}
        <section id="extraction" className="scroll-mt-24 space-y-5">
          <ScrollReveal>
            <div>
              <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-blue-600 dark:text-cyan-400">
                <ScanFace className="h-4 w-4" /> 03 · Cách thức trích xuất mẫu
              </div>
              <h2 className="mt-1 text-2xl font-bold">Biểu diễn Khung xương Bất biến 249 Chiều</h2>
            </div>

            <div className="glass-card mt-5 p-6">
            <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
              <div className="rounded-2xl border border-blue-200/80 bg-blue-50/60 p-5 dark:border-blue-900 dark:bg-blue-950/35">
                <div className="font-mono text-xs font-bold text-blue-700 dark:text-cyan-400">
                  KHỐI 1 · UPPER-BODY POSE (83 CHIỀU)
                </div>
                <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">
                  Trích xuất <strong>25 khớp thân trên</strong> (<code>0..24</code>) bằng MediaPipe{" "}
                  <code>PoseLandmarker</code>, dời gốc về tâm 2 vai (<code>11, 12</code>) và chia cho bề rộng vai,
                  cộng thêm <strong>8 đặc trưng hình học</strong> (góc khuỷu tay, góc vai, khoảng cách cổ tay tới đầu/vai).
                </p>
              </div>

              <div className="rounded-2xl border border-emerald-200/80 bg-emerald-50/60 p-5 dark:border-emerald-900 dark:bg-emerald-950/35">
                <div className="font-mono text-xs font-bold text-emerald-700 dark:text-emerald-400">
                  KHỐI 2 · 2 BÀN TAY (83 × 2 = 166 CHIỀU)
                </div>
                <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">
                  Mỗi bàn tay lấy <strong>21 khớp 3D</strong> chuẩn hóa theo cổ tay (<code>0</code>) và khớp gốc ngón
                  giữa (<code>9</code>), bổ sung <strong>20 đặc trưng hình học</strong> (5 khoảng cách đầu ngón tay và
                  15 góc uốn các đốt ngón).
                </p>
              </div>

              <div className="rounded-2xl border border-amber-200/80 bg-amber-50/60 p-5 dark:border-amber-900 dark:bg-amber-950/35">
                <div className="font-mono text-xs font-bold text-amber-700 dark:text-amber-400">
                  CHUỖI THỜI GIAN · (30, 249)
                </div>
                <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">
                  Mỗi video được lấy mẫu đều <strong>30 khung hình</strong> từ đầu đến cuối tạo thành tensor{" "}
                  <code>(30, 249)</code> cho Deep Learning; với Classical ML, gộp <code>mean + std</code> theo thời
                  gian thành vector <strong>498 chiều</strong>.
                </p>
              </div>
            </div>
          </div>
          </ScrollReveal>
        </section>

        {/* 4. KIẾN TRÚC CÁC MÔ HÌNH SỬ DỤNG & BENCHMARK */}
        <section id="models" className="scroll-mt-24 space-y-6">
          <div>
            <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-blue-600 dark:text-cyan-400">
              <BrainCircuit className="h-4 w-4" /> 04 · Kiến trúc các mô hình & Kết quả
            </div>
            <h2 className="mt-1 text-2xl font-bold">So sánh 3 Thế hệ Mô hình trên 3.315 Nhãn</h2>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="glass-card p-5">
              <div className="flex items-center gap-2 font-bold text-blue-700 dark:text-cyan-400">
                <Layers className="h-4 w-4" /> Classical ML (Baseline)
              </div>
              <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-300">
                <code>LinearSVC</code>, <code>MLPClassifier</code> (256→128) và <code>Random Forest</code> chạy trên
                vector tổng hợp <code>498</code> chiều chuẩn hóa bằng <code>StandardScaler</code>.
              </p>
            </div>
            <div className="glass-card p-5">
              <div className="flex items-center gap-2 font-bold text-indigo-600 dark:text-indigo-400">
                <Layers className="h-4 w-4" /> Sequence RNN (BiLSTM)
              </div>
              <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-300">
                <code>SequenceRNNClassifier</code> 2 tầng LSTM hai chiều (<code>hidden_size=128</code>, dropout{" "}
                <code>0.3</code>) học ngữ cảnh chuyển động liên tiếp theo thời gian.
              </p>
            </div>
            <div className="glass-card p-5">
              <div className="flex items-center gap-2 font-bold text-emerald-600 dark:text-emerald-400">
                <Layers className="h-4 w-4" /> Attention (Transformer)
              </div>
              <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-300">
                <code>SignTransformerClassifier</code> (3 tầng Encoder, 4 Attention Heads, <code>d_model=128</code>) —
                nhẹ nhất (<strong>3.4 MB</strong>) và suy luận nhanh nhất (<strong>0.021 ms</strong>).
              </p>
            </div>
          </div>

          <BenchmarkPage />
        </section>

        {/* 5. DEMO SẢN PHẨM */}
        <section id="demo" className="scroll-mt-24 space-y-5">
          <div>
            <div className="inline-flex items-center gap-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-blue-600 dark:text-cyan-400">
              <Video className="h-4 w-4" /> 05 · Demo Sản phẩm
            </div>
            <h2 className="mt-1 text-2xl font-bold">Thử nghiệm Trực tiếp (Webcam Sliding Window / Video / Ảnh)</h2>
          </div>

          <StudioPage availableModels={availableModels} apiOnline={apiOnline} />
        </section>

        {/* 6. THÔNG TIN LIÊN HỆ & LINK REPO */}
        <footer id="contact" className="scroll-mt-24 border-t border-slate-200 pt-10 pb-8 dark:border-slate-800">
          <div className="glass-card flex flex-col justify-between gap-6 p-6 sm:flex-row sm:items-center">
            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-base font-bold">
                <Code2 className="h-5 w-5 text-blue-600 dark:text-cyan-400" />
                <span>Vietnamese Sign Language Recognition (VSLR Studio)</span>
              </div>
              <p className="text-sm text-slate-600 dark:text-slate-300">
                Đồ án môn học <strong>Pattern Recognition</strong> · Stack: FastAPI, PyTorch, scikit-learn, MediaPipe
                Tasks, React, Tailwind CSS & Docker.
              </p>
            </div>

            <div className="flex flex-wrap gap-3">
              <a
                href="https://github.com/VoVanTuan284/SignLanguage"
                target="_blank"
                rel="noreferrer"
                className="inline-flex min-h-[42px] items-center gap-2 rounded-xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-800 dark:bg-slate-100 dark:text-slate-900 dark:hover:bg-white"
              >
                <Github className="h-4 w-4" />
                GitHub Repository
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
              <a
                href="https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages"
                target="_blank"
                rel="noreferrer"
                className="inline-flex min-h-[42px] items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Database className="h-4 w-4" />
                Dataset Kaggle
              </a>
              <a
                href="#intro"
                onClick={(e) => {
                  e.preventDefault();
                  scrollToSection("intro");
                }}
                className="inline-flex min-h-[42px] items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-semibold text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                <Mail className="h-4 w-4" />
                Về đầu trang
              </a>
            </div>
          </div>
        </footer>
      </main>
    </div>
  );
}

export default App;
