"""Create an ignored offline-page copy for headless-browser DOM checks, not visual review."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "research/experience_reliability/controlled_results/evidence.html"
output = ROOT / "artifacts/evidence_browser_check"
output.mkdir(parents=True, exist_ok=True)
probe = r"""<script>
window.addEventListener('load',()=>{
  setTimeout(()=>{
    const $=id=>document.getElementById(id);
    $('arm').value='tabm_augmented';$('scenario').value='digital_ratings_outage';
    $('policy').value='quality_and_confidence';$('cost').value='0.05';
    $('policy').dispatchEvent(new Event('change'));
    const allReview={coverage:$('coverage').textContent,reviews:$('reviews').textContent,
      detail:$('detail').textContent,notice:$('notice').textContent,cost:$('costvalue').textContent};
    $('scenario').value='missing_30pct';$('policy').value='confidence_only';
    $('policy').dispatchEvent(new Event('change'));
    const active={coverage:$('coverage').textContent,errors:$('errors').textContent,cost:$('costvalue').textContent};
    const payload={width:window.innerWidth,documentWidth:document.documentElement.scrollWidth,
      imageCount:document.images.length,imagesLoaded:Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0),
      selectors:document.querySelectorAll('select').length,allReview,active,
      fullyOffline:!document.querySelector('script[src],link[rel=stylesheet]')};
    const out=document.createElement('pre');out.id='browser-qa-result';out.textContent=JSON.stringify(payload);
    document.body.appendChild(out);
  },300);
});
</script>"""
(output / "probe.html").write_text(
    source.read_text(encoding="utf-8").replace("</body>", probe + "</body>"), encoding="utf-8"
)
print(output / "probe.html")
