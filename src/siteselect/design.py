"""Local visual identity. All markup is static or calculated from constants."""
from base64 import b64encode
from math import cos, sin, pi

CSS = """
<style>
.ss-loop{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.3rem}
.ss-loop>div{position:relative;background:#e8effb;color:#224c86;border-radius:12px;padding:.75rem 1rem}
.ss-loop>div:nth-child(2){background:#def4ee;color:#076556}
.ss-loop>div:last-child{background:#fff0d6;color:#874b08}
.ss-loop>div+div:before{content:"→";position:absolute;left:-1.3rem;width:1.3rem;text-align:center;
 top:calc(50% - .75rem);color:#526c76}
.ss-loop b{font-size:1.08rem}
.ss-loop strong,.ss-loop small{display:block;overflow-wrap:anywhere}
.ss-loop strong{margin:.28rem 0;color:#132f39;line-height:1.25}
.ss-loop small{font-size:.84rem}
@media(max-width:700px){
 .ss-loop{grid-template-columns:1fr;gap:.4rem}
 .ss-loop>div+div:before{content:none}
}
.stMainBlockContainer {max-width:1120px;padding-top:3.7rem;padding-bottom:4rem}
[data-testid=stSidebar] [data-testid=stSidebarUserContent] {padding-top:.25rem}
[data-testid=stSidebar] hr {margin:.35rem 0}
[data-testid=stSidebar] [data-testid=stButton] button {justify-content:flex-start}
.ss-brand:before{content:"";width:42px;height:42px;background:var(--ss-logo) center/contain no-repeat}
.ss-hero:after{content:"";position:absolute;inset:0;background:var(--ss-map) center right/auto 100% no-repeat;pointer-events:none}
[data-testid=stHeadingWithActionElements] h1 {font-size:2rem;letter-spacing:-.045em}
[data-testid=stHeadingWithActionElements] h2 {font-size:1.32rem;letter-spacing:-.025em}
[data-testid=stHeadingWithActionElements] h3 {font-size:1.1rem;letter-spacing:-.015em}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stMetric] {background:white}
[class*="st-key-panel_"] {background:white;border-radius:16px;padding:1rem;
 border:1px solid #dae4e6;box-shadow:0 3px 8px #17333804}
[class*="st-key-example_"] {background:white;border:1px solid #dce6e7;border-radius:15px;
 padding:1.05rem;box-shadow:0 2px 5px #17333804}
[class*="st-key-example_"]:hover {border-color:#89bcb6}
[class*="st-key-example_"] [data-testid=stCaptionContainer] {min-height:3.1rem}
[data-testid=stSidebar] button {justify-content:flex-start}
[data-testid=stMetricValue] {font-variant-numeric:tabular-nums;letter-spacing:-.04em}
.ss-brand{display:flex;align-items:center;gap:11px;color:#123744;font-weight:750;
 font-size:1.38rem;letter-spacing:-.055em;padding:0 0 1rem}
.ss-brand em{font-style:normal;color:#08776a}
.ss-label{font-size:.72rem;letter-spacing:.115em;color:#526c76;font-weight:700;margin:.45rem 0 .15rem}
.ss-hero{background:linear-gradient(105deg,#103844,#0c4c51 75%,#0b5d5b);color:white;
 border-radius:18px;position:relative;overflow:hidden;padding:1.4rem 2rem}
.st-key-draft_view{background:white}
.ss-hero .eyebrow{color:#93e4cf;letter-spacing:.14em;font-size:.71rem;font-weight:700}
.ss-hero .title{font-size:clamp(1.8rem,3.8vw,2.45rem);font-weight:680;letter-spacing:-.045em;
 line-height:1.18;margin:.45rem 0}
.ss-hero .sub{font-size:.98rem;color:#d2e8e7;max-width:60%;line-height:1.5}
.ss-banner{display:flex;justify-content:space-between;align-items:center;gap:.55rem;flex-wrap:wrap;
 color:#4a646e;font-size:.82rem}
.ss-banner b{color:#086156;background:#dcf3eb;padding:.3rem .7rem;border-radius:7px}
.ss-status{font-size:.85rem;line-height:1.7;background:#eff7f5;border-radius:12px;padding:1rem;color:#365c61}
.ss-dot{display:inline-block;background:#08776a;width:.52rem;height:.52rem;border-radius:50%;margin-right:.4rem}
.ss-doc{font-size:.96rem;line-height:1.62;overflow-wrap:anywhere}
.ss-doc .line{padding:.24rem 0}
.ss-doc .section{font-weight:700;color:#056b60;border-top:1px solid #deebea;
 margin-top:1rem;padding-top:.8rem;font-size:1.05rem}
.ss-doc .ref{font-size:.8rem;color:#516c76;padding-bottom:.65rem}
@media(max-width:740px) {
.stMainBlockContainer {padding:3.5rem 1rem 3rem}
.ss-hero {padding:1.4rem 1.15rem}
.ss-hero:after{opacity:.12}
.st-key-review_metrics [data-testid=stHorizontalBlock]{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem}
.st-key-review_metrics [data-testid=stColumn]{min-width:0!important;width:100%!important}
.st-key-review_metrics [data-testid=stMetricValue]{font-size:1.4rem}
.st-key-review_metrics [data-testid=stMetric]{padding:.65rem}
.ss-hero .sub{max-width:95%}
.ss-hero div{position:relative}
[class*="st-key-example_"] [data-testid=stCaptionContainer] {min-height:0}
}
</style>
"""

def art(markup, variable):
    # Streamlit filters inline SVG elements. Use self-contained, inert CSS images.
    start, end = markup.index("<svg"), markup.index("</svg>") + 6
    svg = markup[start:end].replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
    data = b64encode(svg.encode()).decode()
    return f"<style>:root{{--ss-{variable}:url(data:image/svg+xml;base64,{data})}}</style>" + markup[:start] + markup[end:]


BRAND = art("""
<div class="ss-brand"><svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">
<rect width="40" height="40" rx="12" fill="#096b63"/>
<circle cx="20" cy="20" r="11" stroke="#9af0d2" stroke-width="1.8" fill="none"/>
<path d="M20 5v7m0 16v7M5 20h7m16 0h7" stroke="#fff" stroke-width="2" stroke-linecap="round"/>
<path d="m15 20 3.5 3.5L25 17" fill="none" stroke="white" stroke-width="2.6" stroke-linecap="round"/>
</svg><span>SiteSelect <em>AI</em></span></div>
""", "logo")
BANNER = """
<div class="ss-banner"><b>Synthetic demo &nbsp;·&nbsp; MOCK</b>
<span>Fictional studies only &nbsp;·&nbsp; No site contact or external actions</span></div>
"""


LIVE_BANNER = """
<div class="ss-banner"><b style="background:#fff0c9;color:#704500">Synthetic demo &nbsp;·&nbsp; LIVE</b>
<span>Paid calls require approval &nbsp;·&nbsp; Reports save locally</span></div>
"""


def hero():
    paths = []
    for n in range(17):
        points = []
        for j in range(100):
            t = j*pi/50
            r = (19+n*11)*(1+.14*cos(3*t+.05*n)+.07*sin(5*t))
            points.append(f"{272+1.29*r*cos(t):.1f},{91+.84*r*sin(t):.1f}")
        paths.append('<polygon points="' + ' '.join(points) + '"/>')
    return art(f"""
    <div class="ss-hero">
    <svg viewBox="0 0 430 184" preserveAspectRatio="xMaxYMid slice" aria-hidden="true">
      <g stroke="#77d4be" stroke-opacity=".24" stroke-width="1" fill="none">{''.join(paths)}</g>
      <path d="M77 145 C128 143 144 58 196 81 S237 137 289 100 S354 28 439 43" fill="none"
            stroke="#acf9d9" stroke-width="1.7" stroke-dasharray="4 6"/>
      <g fill="#cbfbe8"><circle cx="119" cy="126" r="4"/><circle cx="196" cy="81" r="4"/>
      <circle cx="365" cy="49" r="4"/></g>
      <circle cx="289" cy="100" r="19" fill="#97eed4" fill-opacity=".16" stroke="#86ebca"/>
      <circle cx="289" cy="100" r="6" fill="#f8ca78"/>
      <path d="M289 75v12m0 26v12m-25-25h12m26 0h12" stroke="#d0ffed" stroke-width="2"/>
    </svg>
    <div class="eyebrow">STUDY OVERSIGHT</div>
    <div class="title">Review workspace</div>
    <div class="sub">Check handover progress, investigate blockers or prepare a management report for your review.</div>
    </div>""", "map")
