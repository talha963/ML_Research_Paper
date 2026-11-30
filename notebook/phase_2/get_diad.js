// CIC IoT-DIAD 2024 - partial download (first 20 MB of every needed CSV = more than the 20,000 rows used).
// HOW TO USE: open the DIAD "Browse dataset" page in Chrome, press F12 -> Console, paste this whole file,
// press Enter. Allow "download multiple files" if Chrome asks. Files land in your Downloads folder as
// DIAD__<Folder>__<Subfolder>__<file>.csv  (the folder names are kept in the file name = the attack label).
(async () => {
  const ROOT  = 'Anomaly Detection - Flow Based features';
  const LIMIT = 20 * 1024 * 1024;                       // bytes per file
  const KEEP  = [/^Benign\//i,
                 /^DoS\/DoS[ _-]*(SYN|TCP|UDP)[ _-]*Flood/i,
                 /^DDoS\/DDoS[ _-]*(SYN|SynonymousIP|TCP|UDP|ICMP)[ _-]*Flood/i,
                 /^Recon\//i,
                 /^Spoofing\/ARP/i];
  const base  = location.href.split('browse.php')[0];
  const files = [];

  async function crawl(p) {
    const html = await (await fetch(base + 'browse.php?p=' + encodeURIComponent(p))).text();
    const doc = new DOMParser().parseFromString(html, 'text/html');
    for (const li of doc.querySelectorAll('li')) {
      for (const a of li.querySelectorAll('a')) {
        const href = a.getAttribute('href') || '';
        const url = new URL(href, base);
        if (/browse\.php/i.test(url.pathname)) {                       // a folder (skip the "Up" link)
          const sub = url.searchParams.get('p');
          if (sub && sub.length > p.length && sub.startsWith(p)) await crawl(sub);
        } else if (/download/i.test(a.textContent)) {                  // a file
          const m = li.textContent.match(/[A-Za-z0-9][\w .()\-]*\.csv/i);          // file name without the icon
          if (!m) continue;
          const name = m[0].trim();
          const rel = p.slice(ROOT.length).replace(/^\/+/, '');
          files.push({ rel: (rel ? rel + '/' : '') + name, url: url.href });
        }
      }
    }
  }

  async function firstBytes(url) {
    const res = await fetch(url, { headers: { Range: 'bytes=0-' + (LIMIT - 1) } });
    if (!res.ok && res.status !== 206) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader(); const chunks = []; let n = 0;
    while (n < LIMIT) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); n += value.length; }
    try { await reader.cancel(); } catch (e) {}
    let buf = new Uint8Array(n), o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    buf = buf.slice(0, Math.min(n, LIMIT));
    const last = buf.lastIndexOf(10);                                  // cut at the last complete line
    return last > 0 ? buf.slice(0, last + 1) : buf;
  }

  console.log('Listing folders ...');
  await crawl(ROOT);
  const todo = files.filter(f => KEEP.some(r => r.test(f.rel)));
  console.log(`Found ${files.length} CSV files, downloading ${todo.length}:`);
  todo.forEach(f => console.log('  ' + f.rel));
  for (let i = 0; i < todo.length; i++) {
    const f = todo[i];
    try {
      const data = await firstBytes(f.url);
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([data], { type: 'text/csv' }));
      a.download = 'DIAD__' + f.rel.split('/').join('__').replace(/[^\w .()\-]/g, '_');
      document.body.appendChild(a); a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 5000);
      console.log(`[${i + 1}/${todo.length}] ${f.rel}  ${(data.length / 1048576).toFixed(1)} MB`);
      await new Promise(r => setTimeout(r, 1000));
    } catch (e) { console.warn(`FAILED ${f.rel}: ${e}`); }
  }
  console.log('DONE. Now run make_diad_zip.ps1 in PowerShell.');
})();
