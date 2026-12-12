"""Persian RTL web UI on the standard-library HTTP server.

White/orange AtillAI theme, no external assets, no JavaScript framework:
set the synthetic-data size, seed, threshold and L2 strength, run the
pipeline, and read the metrics / calibration / threshold / subgroup
tables.  The SYNTHETIC label and not-a-medical-device disclaimer are shown
prominently on every page, before and after a run.  All rendered values
come from the pipeline result; user input is parsed as numbers only.

This is a local demo server.  Do not expose it to a network you do not
trust; it has no authentication and is not hardened for production.
"""

from __future__ import annotations

import html
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .pipeline import DISCLAIMER, run_pipeline

__all__ = ["render_page", "serve"]

_MAX_BODY = 100_000  # bytes; the form is tiny

_STYLE = """
:root{--orange:#f97316;--orange-dark:#ea580c;--ink:#1f2937;--muted:#6b7280;
--line:#fed7aa;--bg:#fff7ed}
*{box-sizing:border-box}
body{margin:0;font-family:Tahoma,'Segoe UI',sans-serif;background:var(--bg);
color:var(--ink);line-height:1.9}
header{background:linear-gradient(135deg,var(--orange),var(--orange-dark));
color:#fff;padding:1.4rem 1rem;text-align:center}
header h1{margin:0;font-size:1.5rem}
header p{margin:.2rem 0 0;opacity:.92;font-size:.92rem}
main{max-width:920px;margin:1.2rem auto;padding:0 1rem 2.5rem}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;
padding:1.1rem 1.2rem;margin-bottom:1.1rem;box-shadow:0 2px 10px rgba(249,115,22,.08)}
label{display:block;font-weight:bold;margin:.7rem 0 .25rem}
input[type=number]{padding:.45rem .6rem;border:1px solid var(--line);
border-radius:8px;direction:ltr;text-align:left;width:100%}
.row{display:flex;gap:1rem;flex-wrap:wrap}
.row>div{flex:1;min-width:150px}
button{background:var(--orange);color:#fff;border:0;border-radius:10px;
padding:.65rem 1.6rem;font-size:1rem;cursor:pointer;margin-top:1rem}
button:hover{background:var(--orange-dark)}
table{width:100%;border-collapse:collapse;margin:.6rem 0;font-size:.94rem}
th,td{border:1px solid var(--line);padding:.4rem .6rem;text-align:center}
th{background:#ffedd5}
td:first-child,th:first-child{text-align:right}
.warn{background:#fef2f2;border:1px solid #fecaca;color:#991b1b;border-radius:10px;
padding:.7rem 1rem}
.note{color:var(--muted);font-size:.88rem}
a{color:var(--orange-dark)}
code{direction:ltr;unicode-bidi:embed;background:#ffedd5;padding:0 .3rem;border-radius:5px}
"""

_WARNING_FA = (
    "<div class='warn'><strong>⚠️ دادهٔ مصنوعی (SYNTHETIC) — وسیلهٔ پزشکی نیست:</strong> "
    "این صفحه فقط یک نمونهٔ آموزشی روی دادهٔ مصنوعیِ تولیدشده در کد است؛ "
    "برای تشخیص، غربالگری یا تصمیم درمانی استفاده نکنید و اعداد آن شواهد بالینی نیستند."
    f"<br><span dir='ltr'>{html.escape(DISCLAIMER)}</span></div>"
)


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _result_html(result: dict) -> str:
    m = result["test_metrics"]
    rows = [
        ("ROC AUC", _fmt(m["roc_auc"])),
        ("حساسیت (Sensitivity)", _fmt(m["sensitivity"])),
        ("ویژگی (Specificity)", _fmt(m["specificity"])),
        ("PPV", _fmt(m["ppv"])),
        ("NPV", _fmt(m["npv"])),
        ("دقت متوازن (Balanced accuracy)", _fmt(m["balanced_accuracy"])),
        ("F1", _fmt(m["f1"])),
        ("Brier score", _fmt(m["brier_score"])),
        ("ECE (خطای کالیبراسیون)", _fmt(m["ece"])),
    ]
    body = "".join(
        f"<tr><td>{html.escape(name)}</td><td dir='ltr'>{value}</td></tr>"
        for name, value in rows
    )
    calib = "".join(
        "<tr>"
        f"<td dir='ltr'>[{b['bin_lower']:.2f}, {b['bin_upper']:.2f})</td>"
        f"<td>{b['count']}</td>"
        f"<td dir='ltr'>{_fmt(b['mean_predicted'])}</td>"
        f"<td dir='ltr'>{_fmt(b['observed_rate'])}</td></tr>"
        for b in result["calibration_bins"]
    )
    thresholds = "".join(
        "<tr>"
        f"<td dir='ltr'>{r['threshold']:.2f}</td>"
        f"<td dir='ltr'>{_fmt(r['sensitivity'])}</td>"
        f"<td dir='ltr'>{_fmt(r['specificity'])}</td>"
        f"<td dir='ltr'>{_fmt(r['ppv'])}</td>"
        f"<td dir='ltr'>{_fmt(r['npv'])}</td></tr>"
        for r in result["threshold_table"]
    )

    def subgroup_rows(groups: dict) -> str:
        return "".join(
            "<tr>"
            f"<td dir='ltr'>{html.escape(str(name))}</td><td>{g['n']}</td>"
            f"<td dir='ltr'>{_fmt(g['roc_auc'])}</td>"
            f"<td dir='ltr'>{_fmt(g['sensitivity'])}</td>"
            f"<td dir='ltr'>{_fmt(g['specificity'])}</td>"
            f"<td dir='ltr'>{_fmt(g['ppv'])}</td>"
            f"<td dir='ltr'>{_fmt(g['brier'])}</td></tr>"
            for name, g in groups.items()
        )

    d = result["data"]
    return f"""
<section class="card">
<h2>نتایج روی مجموعهٔ آزمون مصنوعی</h2>
<p class="note">رکورد مصنوعی: {d['n_total']} (آموزش {d['n_train']} / آزمون {d['n_test']})،
بذر (seed) {result['seed']}، آستانه {result['threshold']} —
TP={m['tp']}، FP={m['fp']}، TN={m['tn']}، FN={m['fn']}</p>
<table><tr><th>شاخص</th><th>مقدار</th></tr>{body}</table>
<h3>کالیبراسیون</h3>
<table><tr><th>بازه</th><th>N</th><th>میانگین پیش‌بینی</th><th>نرخ مشاهده‌شده</th></tr>{calib}</table>
<h3>تحلیل آستانه</h3>
<table><tr><th>آستانه</th><th>حساسیت</th><th>ویژگی</th><th>PPV</th><th>NPV</th></tr>{thresholds}</table>
<h3>زیرگروه‌ها بر اساس جنس (ویژگی مصنوعی)</h3>
<table><tr><th>زیرگروه</th><th>N</th><th>ROC AUC</th><th>حساسیت</th><th>ویژگی</th><th>PPV</th><th>Brier</th></tr>
{subgroup_rows(result['subgroups']['by_sex'])}</table>
<h3>زیرگروه‌ها بر اساس گروه سنی</h3>
<table><tr><th>زیرگروه</th><th>N</th><th>ROC AUC</th><th>حساسیت</th><th>ویژگی</th><th>PPV</th><th>Brier</th></tr>
{subgroup_rows(result['subgroups']['by_age_group'])}</table>
<p class="note">شکاف‌های زیرگروهی روی دادهٔ مصنوعی صرفاً نمایشی‌اند و گواهی انصاف (fairness) برای هیچ جمعیت واقعی نیستند.</p>
</section>"""


def render_page(
    result: Optional[dict] = None,
    error: Optional[str] = None,
    *,
    n: int = 800,
    seed: int = 42,
    threshold: float = 0.5,
    l2: float = 0.01,
) -> str:
    """Render the full RTL page (form + optional result / error)."""
    error_html = (
        f"<section class='card'><p class='warn'>{html.escape(error)}</p></section>"
        if error
        else ""
    )
    result_html = _result_html(result) if result is not None else ""
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>مدل خطر بیماری — نمونهٔ آموزشی آتیلا (دادهٔ مصنوعی)</title>
<style>{_STYLE}</style></head>
<body>
<header>
<h1>مدل خطر بیماری با رگرسیون لجستیک</h1>
<p>نمونه‌کد آموزشی AtillAI — فقط دادهٔ مصنوعی (SYNTHETIC) · <a href="https://atillai.ir" style="color:#fff">atillai.ir</a></p>
</header>
<main>
<section class="card">{_WARNING_FA}
<p>رگرسیون لجستیک از صفر (گرادیان کاهشی + جریمهٔ L2) روی دادهٔ مصنوعیِ
برچسب‌خورده آموزش داده می‌شود: تقسیم طبقه‌بندی‌شدهٔ آموزش/آزمون،
استانداردسازی بدون نشت داده، و گزارش AUC، حساسیت، ویژگی، PPV، NPV،
کالیبراسیون، تحلیل آستانه و ممیزی زیرگروه‌ها.</p>
<form method="post" action="/run">
<div class="row">
<div><label for="n">تعداد رکورد مصنوعی</label>
<input type="number" id="n" name="n" value="{n}" min="40" max="5000" step="1"></div>
<div><label for="seed">بذر تصادفی (seed)</label>
<input type="number" id="seed" name="seed" value="{seed}" step="1"></div>
<div><label for="threshold">آستانهٔ تصمیم</label>
<input type="number" id="threshold" name="threshold" value="{threshold}" min="0.01" max="0.99" step="0.01"></div>
<div><label for="l2">جریمهٔ L2</label>
<input type="number" id="l2" name="l2" value="{l2}" min="0" max="1" step="0.001"></div>
</div>
<button type="submit">اجرای خط لوله روی دادهٔ مصنوعی</button>
</form>
<p class="note">سرور نمایشی محلی روی <code>http.server</code> کتابخانهٔ استاندارد؛
بدون احراز هویت — روی شبکهٔ نامطمئن منتشر نکنید.</p>
</section>
{error_html}
{result_html}
<section class="card">{_WARNING_FA}</section>
</main>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def _send(self, body: str, status: int = 200) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path in ("/", "/index.html"):
            self._send(render_page())
        else:
            self._send(render_page(error="صفحه یافت نشد (404)."), status=404)

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        if self.path != "/run":
            self._send(render_page(error="صفحه یافت نشد (404)."), status=404)
            return
        try:
            length = min(int(self.headers.get("Content-Length", 0)), _MAX_BODY)
            form = urllib.parse.parse_qs(
                self.rfile.read(length).decode("utf-8", "replace")
            )
            n = int(form.get("n", ["800"])[0])
            seed = int(form.get("seed", ["42"])[0])
            threshold = float(form.get("threshold", ["0.5"])[0])
            l2 = float(form.get("l2", ["0.01"])[0])
            if not 40 <= n <= 5000:
                raise ValueError("تعداد رکورد باید بین ۴۰ و ۵۰۰۰ باشد.")
            if not 0.0 < threshold < 1.0:
                raise ValueError("آستانه باید بین ۰ و ۱ باشد.")
            if not 0.0 <= l2 <= 1.0:
                raise ValueError("جریمهٔ L2 باید بین ۰ و ۱ باشد.")
            result = run_pipeline(n=n, seed=seed, threshold=threshold, l2=l2)
            self._send(
                render_page(result, n=n, seed=seed, threshold=threshold, l2=l2)
            )
        except (ValueError, TypeError) as exc:
            self._send(render_page(error=f"ورودی نامعتبر: {exc}"), status=400)

    def log_message(self, format: str, *args: object) -> None:
        pass  # keep the demo terminal quiet


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the local demo server (blocking; Ctrl-C to stop)."""
    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"Serving SYNTHETIC demo UI at http://{host}:{port} (Ctrl-C to stop)")
    print(DISCLAIMER)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
