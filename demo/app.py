r"""Ứng dụng Demo trực quan cho đồ án Vietnamese-SLM-PEFT (Tornado Web App).

Chạy trực tiếp trong .venv hiện có mà không cần cài thêm thư viện ngoài requirements.txt:
    .\.venv\Scripts\python.exe demo/app.py
Chế độ kiểm thử giao diện CPU không cần GPU:
    .\.venv\Scripts\python.exe demo/app.py --mock --port 7860
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ADAPTER = ROOT / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter"
SYSTEM_PROMPT = "Bạn là hệ thống phân loại cảm xúc tiếng Việt."
USER_PROMPT = (
    "Hãy phân loại cảm xúc của phản hồi sau thành\n"
    "một trong ba nhãn: Tiêu cực, Trung tính, Tích cực.\n"
    "Chỉ trả về tên nhãn.\n\n"
    "Phản hồi: {sentence}"
)
LABELS = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực", -1: "Không hợp lệ"}

SAMPLE_FEEDBACKS = [
    "Thầy giảng bài rất nhiệt tình, ví dụ trực quan dễ hiểu và luôn giải đáp thắc mắc của sinh viên.",
    "Phòng học quá nóng, máy chiếu thường xuyên bị mờ và giảng viên đi trễ nhiều buổi.",
    "Môn học được tổ chức vào chiều thứ tư hàng tuần tại phòng B203.",
    "Cô giảng lý thuyết khá dễ hiểu nhưng bài tập thực hành còn ít và thời gian làm bài hơi gấp.",
    "Tài liệu môn học gồm 6 chương được đăng tải trên hệ thống học trực tuyến.",
]


def normalize_for_model(text: str) -> str:
    raw = unicodedata.normalize("NFC", text)
    return re.sub(r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+", " ", raw.strip())


def load_real_benchmarks(root: Path = ROOT) -> dict[str, Any]:
    """Đọc số liệu thực tế từ results/ đã chạy (tuyệt đối không tạo số liệu giả)."""
    def _read_json(path: Path) -> dict[str, Any] | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def _summarize_metrics(m: dict[str, Any] | None) -> dict[str, Any] | None:
        if not m:
            return None
        nf1 = next((x["f1"] for x in m.get("per_class", []) if x.get("id") == 1), None)
        return {
            "macro_f1": round(m["macro_f1"] * 100, 4),
            "accuracy": round(m["accuracy"] * 100, 4),
            "weighted_f1": round(m["weighted_f1"] * 100, 4),
            "neutral_f1": round(nf1 * 100, 4) if nf1 is not None else None,
            "invalid_count": m.get("invalid_count", 0),
            "total": m.get("total"),
        }

    z_val = _read_json(root / "results/e0_uit_vsfc_qwen3b_zero_shot_nf4/58c711ad890d4058846fb3fe97392a0a/metrics.json")
    f_val = _read_json(root / "results/e0_uit_vsfc_qwen3b_few_shot_5_nf4/9f1784f2462845a6867165897dad0422/metrics.json")

    e1_val = None
    eval_manifest = _read_json(root / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/candidate_eval_manifest.json")
    if eval_manifest and eval_manifest.get("results_dir"):
        e1_val = _read_json(root / eval_manifest["results_dir"] / "metrics.json")

    test_summary = _read_json(root / "results/final_test_uit_vsfc/official_test/test_summary.json")
    return {
        "validation": {
            "e0_zero_shot": _summarize_metrics(z_val),
            "e0_five_shot": _summarize_metrics(f_val),
            "e1_qlora": _summarize_metrics(e1_val),
        },
        "test": {
            "base_zero_shot": _summarize_metrics(test_summary.get("base_zero_shot_metrics")) if test_summary else None,
            "e1_qlora": _summarize_metrics(test_summary.get("e1_qlora_best_metrics")) if test_summary else None,
        },
        "best_adapter_ready": (root / "adapters/e1_uit_vsfc_qwen3b_qlora_nf4/best_adapter/COMPLETE").is_file(),
    }


class SentimentEngine:
    """Bộ suy luận song song Base Zero-shot vs E1 QLoRA trên cùng một nền Qwen2.5-3B NF4."""

    def __init__(self, *, mock: bool = False, adapter_dir: Path = DEFAULT_ADAPTER) -> None:
        self.mock = mock
        self.adapter_dir = adapter_dir
        self.has_adapter = False
        self.model = None
        self.tokenizer = None
        self.config = None
        self.options: dict[str, Any] = {}
        self.gpu_name = "CPU (Chế độ kiểm thử giao diện --mock)"

        if not mock:
            self._load_real()

    def _load_real(self) -> None:
        os.environ.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_DEACTIVATE_ASYNC_LOAD="1",
            USE_HUB_KERNELS="0",
        )
        import torch
        from transformers import AutoTokenizer
        from src.e1_config import load_e1
        from src.evaluation.generation import generation_options

        self.config = load_e1()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model.tokenizer_id,
            revision=self.config.model.tokenizer_revision,
            cache_dir=str(ROOT / ".cache/huggingface/hub"),
            local_files_only=True,
            trust_remote_code=False,
        )
        if (self.adapter_dir / "adapter_model.safetensors").is_file():
            from src.models.qwen_qlora import load_model

            loaded = load_model(
                self.config,
                "inference",
                adapter_dir=self.adapter_dir,
                metadata={
                    "model_id": self.config.model.model_id,
                    "model_revision": self.config.model.model_revision,
                    "research_hash": self.config.research_hash(),
                },
            )
            self.model = loaded.model
            self.has_adapter = True
        else:
            from scripts.evaluate_uit_vsfc_zero_shot import load_base
            from src.e0_config import load_e0

            self.model = load_base(load_e0())
            self.has_adapter = False

        self.options = generation_options(self.config, self.model)
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    def _infer_single(self, text: str, *, use_adapter: bool) -> dict[str, Any]:
        clean = normalize_for_model(text)
        if not clean:
            raise ValueError("Phản hồi không được để trống.")
        if self.mock:
            t0 = perf_counter()
            lower = clean.lower()
            if any(w in lower for w in ("nóng", "hỏng", "trễ", "nhàm chán", "không hiểu", "tệ", "khó chịu")):
                pred = 0
            elif any(w in lower for w in ("nhiệt tình", "dễ hiểu", "hài lòng", "bổ ích", "tuyệt")):
                pred = 2
            else:
                pred = 1
            return {
                "label_id": pred,
                "label_name": LABELS[pred],
                "raw_completion": LABELS[pred],
                "input_tokens": len(clean.split()) + 65,
                "latency_ms": round((perf_counter() - t0) * 1000, 2),
                "mode": "mock",
            }

        import torch
        from src.evaluation.classification import parse_completion
        from src.evaluation.generation import split_completion

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(sentence=clean)},
        ]
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        device = next(self.model.parameters()).device
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.ones_like(inp)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = perf_counter()
        with torch.inference_mode():
            if self.has_adapter and not use_adapter:
                with self.model.disable_adapter():
                    out = self.model.generate(input_ids=inp, attention_mask=mask, **self.options)
            else:
                out = self.model.generate(input_ids=inp, attention_mask=mask, **self.options)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (perf_counter() - t0) * 1000.0

        gen_tokens = out[0, len(ids):].cpu().tolist()
        gen = self.config.experiment.generation
        new_tokens, _ = split_completion(gen_tokens, gen.eos_token_id, gen.pad_token_id, gen.max_new_tokens)
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pred_id = parse_completion(decoded, self.config.dataset)
        return {
            "label_id": pred_id,
            "label_name": LABELS.get(pred_id, "Không hợp lệ"),
            "raw_completion": decoded,
            "input_tokens": len(ids),
            "latency_ms": round(latency_ms, 2),
            "mode": "qlora" if (self.has_adapter and use_adapter) else "base_zero_shot",
        }

    def predict_compare(self, text: str) -> dict[str, Any]:
        base = self._infer_single(text, use_adapter=False)
        qlora = self._infer_single(text, use_adapter=True) if (self.has_adapter or self.mock) else None
        return {
            "sentence": normalize_for_model(text),
            "base_zero_shot": base,
            "e1_qlora": qlora,
            "changed": (qlora is not None and qlora["label_id"] != base["label_id"]),
        }

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        items = []
        counts = Counter()
        for idx, raw in enumerate(texts):
            if not raw or not raw.strip():
                continue
            res = self.predict_compare(raw)
            active = res["e1_qlora"] if res["e1_qlora"] is not None else res["base_zero_shot"]
            counts[active["label_name"]] += 1
            items.append({"index": idx + 1, **res})
        return {"count": len(items), "distribution": dict(counts), "items": items}


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vietnamese-SLM-PEFT — Demo Phân loại Cảm xúc Tiếng Việt</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc;
    --accent: #10b981; --blue: #38bdf8; --warn: #f59e0b; --neg: #ef4444; --border: #334155;
  }
  * { box-sizing: border-box; font-family: "Segoe UI", system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.55; }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 28px 20px 60px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }
  h1 { font-size: 1.55rem; margin: 0; color: #fff; }
  .sub { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
  .pill { background: #064e3b; color: #a7f3d0; padding: 6px 12px; border-radius: 999px; font-size: 0.84rem; font-weight: 600; }
  .tabs { display: flex; gap: 8px; margin-bottom: 20px; }
  .tab { background: var(--card); color: var(--muted); border: 1px solid var(--border); padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #052e16; border-color: var(--accent); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }
  textarea { width: 100%; min-height: 110px; background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 0.98rem; resize: vertical; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; align-items: center; }
  button.primary { background: var(--accent); color: #052e16; border: none; padding: 10px 20px; border-radius: 10px; font-weight: 700; cursor: pointer; font-size: 0.95rem; }
  button.secondary { background: #334155; color: #e2e8f0; border: none; padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-top: 16px; }
  .badge { display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 1rem; margin: 6px 0; }
  .b-pos { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid #10b981; }
  .b-neg { background: rgba(239,68,68,0.2); color: #f87171; border: 1px solid #ef4444; }
  .b-neu { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid #f59e0b; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }
  th, td { border-bottom: 1px solid var(--border); padding: 10px 8px; text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .meta { color: var(--muted); font-size: 0.85rem; }
  .samples { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Vietnamese-SLM-PEFT — Phân loại Cảm xúc Phản hồi Sinh viên</h1>
      <div class="sub">Qwen2.5-3B-Instruct NF4 4-bit · So sánh trực tiếp Base Zero-shot &amp; QLoRA (0,48% tham số)</div>
    </div>
    <div class="pill" id="statusPill">Đang kết nối...</div>
  </header>

  <div class="tabs">
    <button class="tab active" onclick="showTab('single', this)">1. Phân tích &amp; So sánh đơn</button>
    <button class="tab" onclick="showTab('batch', this)">2. Phân loại theo lô (CSV)</button>
    <button class="tab" onclick="showTab('bench', this)">3. Kết quả Thực nghiệm E0 / E1 / Test</button>
  </div>

  <div id="tab-single" class="panel active">
    <div class="card">
      <label for="inputText"><strong>Nhập phản hồi sinh viên tiếng Việt:</strong></label>
      <textarea id="inputText" placeholder="Ví dụ: Thầy giảng bài rất dễ hiểu và nhiệt tình hỗ trợ sinh viên..."></textarea>
      <div class="samples" id="sampleBtns"></div>
      <div class="row">
        <button class="primary" onclick="runSingle()">Phân loại ngay</button>
        <span class="meta" id="singleMsg"></span>
      </div>
    </div>
    <div class="grid2" id="singleResult" style="display:none;">
      <div class="card">
        <div class="meta">Mô hình nền (Base Zero-shot — không adapter)</div>
        <div id="baseBadge"></div>
        <div class="meta" id="baseMeta"></div>
      </div>
      <div class="card" style="border-color: var(--accent);">
        <div class="meta">Mô hình tinh chỉnh (E1 QLoRA — 14,97M tham số LoRA)</div>
        <div id="qloraBadge"></div>
        <div class="meta" id="qloraMeta"></div>
      </div>
    </div>
  </div>

  <div id="tab-batch" class="panel">
    <div class="card">
      <label for="batchText"><strong>Nhập nhiều phản hồi (mỗi dòng một câu):</strong></label>
      <textarea id="batchText" style="min-height:150px;"></textarea>
      <div class="row">
        <button class="primary" onclick="runBatch()">Phân loại toàn bộ lô</button>
        <button class="secondary" onclick="exportCsv()">Tải kết quả CSV</button>
        <span class="meta" id="batchMsg"></span>
      </div>
      <div id="batchSummary" style="margin-top:14px;"></div>
      <table id="batchTable" style="display:none;">
        <thead><tr><th>#</th><th>Phản hồi</th><th>Base Zero-shot</th><th>E1 QLoRA</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div id="tab-bench" class="panel">
    <div class="card">
      <h3 style="margin-top:0;">Bảng kết quả đo thực tế trên UIT-VSFC (Validation &amp; Test)</h3>
      <div class="meta">Tự động đọc trực tiếp từ tệp kết quả JSON trong thư mục <code>results/</code> — không dùng số liệu giả.</div>
      <table>
        <thead><tr><th>Tập &amp; Phương pháp</th><th>Macro-F1 (%)</th><th>Accuracy (%)</th><th>Weighted-F1 (%)</th><th>F1 Trung tính (%)</th><th>Số mẫu</th></tr></thead>
        <tbody id="benchBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let lastBatch = [];
function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}
function badgeHtml(res) {
  if (!res) return '<span class="badge b-neu">Chưa nạp adapter E1</span>';
  const cls = res.label_id === 2 ? 'b-pos' : (res.label_id === 0 ? 'b-neg' : 'b-neu');
  return `<span class="badge ${cls}">${res.label_name}</span>`;
}
async function init() {
  const st = await (await fetch('/api/status')).json();
  document.getElementById('statusPill').textContent =
    `${st.gpu_name} · ${st.has_adapter ? 'Đã nạp Best Adapter E1' : (st.mock ? 'Chế độ Mock CPU' : 'Chỉ Base Zero-shot')}`;
  const sb = document.getElementById('sampleBtns');
  st.samples.forEach((s, i) => {
    const b = document.createElement('button');
    b.className = 'secondary';
    b.textContent = `Mẫu ${i+1}`;
    b.onclick = () => { document.getElementById('inputText').value = s; };
    sb.appendChild(b);
  });
  document.getElementById('batchText').value = st.samples.join('\\n');

  const bm = await (await fetch('/api/benchmarks')).json();
  const rows = [
    ['Validation · E0 Zero-shot', bm.validation.e0_zero_shot],
    ['Validation · E0 Five-shot', bm.validation.e0_five_shot],
    ['Validation · E1 QLoRA (Best)', bm.validation.e1_qlora],
    ['Test · Base Zero-shot', bm.test.base_zero_shot],
    ['Test · E1 QLoRA (Best)', bm.test.e1_qlora],
  ];
  const tb = document.getElementById('benchBody');
  tb.innerHTML = rows.map(([name, m]) => m
    ? `<tr><td><strong>${name}</strong></td><td>${m.macro_f1.toFixed(4)}</td><td>${m.accuracy.toFixed(4)}</td><td>${m.weighted_f1.toFixed(4)}</td><td>${m.neutral_f1 !== null ? m.neutral_f1.toFixed(4) : '—'}</td><td>${m.total}</td></tr>`
    : `<tr><td>${name}</td><td colspan="5" class="meta">Chưa chạy thực nghiệm này</td></tr>`
  ).join('');
}
async function runSingle() {
  const text = document.getElementById('inputText').value.trim();
  if (!text) return;
  document.getElementById('singleMsg').textContent = 'Đang suy luận...';
  const r = await (await fetch('/api/predict', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text})
  })).json();
  document.getElementById('singleMsg').textContent = r.changed ? 'QLoRA đã thay đổi dự đoán so với Base!' : 'Hai mô hình cùng dự đoán.';
  document.getElementById('singleResult').style.display = 'grid';
  document.getElementById('baseBadge').innerHTML = badgeHtml(r.base_zero_shot);
  document.getElementById('baseMeta').textContent = `Đầu ra thô: "${r.base_zero_shot.raw_completion}" · ${r.base_zero_shot.input_tokens} token · ${r.base_zero_shot.latency_ms} ms`;
  document.getElementById('qloraBadge').innerHTML = badgeHtml(r.e1_qlora);
  document.getElementById('qloraMeta').textContent = r.e1_qlora
    ? `Đầu ra thô: "${r.e1_qlora.raw_completion}" · ${r.e1_qlora.input_tokens} token · ${r.e1_qlora.latency_ms} ms`
    : 'Chưa tìm thấy best_adapter đã huấn luyện.';
}
async function runBatch() {
  const lines = document.getElementById('batchText').value.split(/\\r?\\n/).filter(l => l.trim());
  if (!lines.length) return;
  document.getElementById('batchMsg').textContent = `Đang xử lý ${lines.length} câu...`;
  const r = await (await fetch('/api/batch', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({texts: lines})
  })).json();
  lastBatch = r.items;
  document.getElementById('batchMsg').textContent = `Hoàn tất ${r.count} phản hồi.`;
  document.getElementById('batchSummary').innerHTML = Object.entries(r.distribution)
    .map(([k, v]) => `<span class="pill" style="margin-right:8px;">${k}: ${v}</span>`).join('');
  const tbl = document.getElementById('batchTable');
  tbl.style.display = 'table';
  tbl.querySelector('tbody').innerHTML = r.items.map(it =>
    `<tr><td>${it.index}</td><td>${it.sentence}</td><td>${it.base_zero_shot.label_name}</td><td>${it.e1_qlora ? it.e1_qlora.label_name : '—'}</td></tr>`
  ).join('');
}
function exportCsv() {
  if (!lastBatch.length) return;
  const header = 'index,sentence,base_zero_shot,e1_qlora\\n';
  const body = lastBatch.map(it =>
    `${it.index},"${it.sentence.replace(/"/g, '""')}","${it.base_zero_shot.label_name}","${it.e1_qlora ? it.e1_qlora.label_name : ''}"`
  ).join('\\n');
  const blob = new Blob(['\\uFEFF' + header + body], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'uit_vsfc_demo_predictions.csv';
  a.click();
}
init();
</script>
</body>
</html>
"""


def build_tornado_app(engine: SentimentEngine):
    import tornado.web

    class MainHandler(tornado.web.RequestHandler):
        def get(self):
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.write(HTML_PAGE)

    class StatusHandler(tornado.web.RequestHandler):
        def get(self):
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps({
                "mock": engine.mock,
                "has_adapter": engine.has_adapter,
                "gpu_name": engine.gpu_name,
                "samples": SAMPLE_FEEDBACKS,
            }, ensure_ascii=False))

    class BenchmarksHandler(tornado.web.RequestHandler):
        def get(self):
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps(load_real_benchmarks(), ensure_ascii=False))

    class PredictHandler(tornado.web.RequestHandler):
        def post(self):
            body = json.loads(self.request.body.decode("utf-8"))
            result = engine.predict_compare(body.get("text", ""))
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps(result, ensure_ascii=False))

    class BatchHandler(tornado.web.RequestHandler):
        def post(self):
            body = json.loads(self.request.body.decode("utf-8"))
            result = engine.predict_batch(body.get("texts", []))
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps(result, ensure_ascii=False))

    return tornado.web.Application([
        (r"/", MainHandler),
        (r"/api/status", StatusHandler),
        (r"/api/benchmarks", BenchmarksHandler),
        (r"/api/predict", PredictHandler),
        (r"/api/batch", BatchHandler),
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--mock", action="store_true", help="Chạy chế độ kiểm thử CPU không nạp GPU.")
    args = parser.parse_args(argv)

    import tornado.ioloop

    engine = SentimentEngine(mock=args.mock, adapter_dir=args.adapter_dir)
    app = build_tornado_app(engine)
    app.listen(args.port, address=args.host)
    print(f"Vietnamese-SLM-PEFT Demo đang chạy tại http://{args.host}:{args.port} ({engine.gpu_name})", flush=True)
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
