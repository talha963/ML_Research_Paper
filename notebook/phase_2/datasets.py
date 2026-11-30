"""
Loading and aligning CIC-IoT 2023 (dataset A) and CIC-IoMT 2024 (dataset B).

Both datasets come from the Canadian Institute for Cybersecurity and use the same feature extractor,
so their columns can be matched by name. CIC-IoMT 2024 names the TTL feature 'Duration' (as in the
original CIC-IoT 2023 release); the MERGED_CSV version of CIC-IoT 2023 calls it 'Time_To_Live'.

Labels are mapped to CIC-IoT 2023 style names first (e.g. 'TCP_IP-DDoS-SYN3_train.pcap.csv' ->
'DDOS-SYN_FLOOD'), then to one of the label schemes defined below.
"""
import glob, io, os, re, time, zipfile
from collections import Counter

import joblib
import numpy as np
import pandas as pd

LABEL = 'Label'

# The 39 features of CIC-IoT 2023 MERGED_CSV (Phase 1)
CANONICAL_FEATURES = [
    'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number', 'syn_flag_number',
    'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number',
    'ack_count', 'syn_count', 'fin_count', 'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH',
    'IRC', 'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 'Min', 'Max', 'AVG',
    'Std', 'Tot size', 'IAT', 'Number', 'Variance']

_norm = lambda c: re.sub(r'[^a-z0-9]', '', str(c).lower())
_CANON = {_norm(c): c for c in CANONICAL_FEATURES}
_CANON['duration'] = 'Time_To_Live'          # CIC-IoMT 2024 / original CIC-IoT 2023 name for TTL


def canonical_columns(columns):
    """Maps raw column names to canonical feature names. Returns {raw: canonical}."""
    out = {}
    for c in columns:
        k = _norm(c)
        if k in _CANON and _CANON[k] not in out.values():
            out[c] = _CANON[k]
    return out


def _clean(d, label_col=LABEL):
    d = d[d[label_col].notna()].copy()                    # broken lines without a label (pandas 3 keeps NaN in astype(str))
    d[label_col] = d[label_col].astype(str).str.strip().str.upper()
    feats = [c for c in d.columns if c != label_col]
    d[feats] = d[feats].apply(pd.to_numeric, errors='coerce').astype('float32')
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan)
    return d


def random_rows(fh, n, seed, chunksize=200000):
    """Uniform random sample of n rows of a CSV without loading it whole (bottom-k of random keys,
    read in chunks). Every row of the file has the same chance to be chosen."""
    rng = np.random.default_rng(seed); best = None
    for ch in pd.read_csv(fh, chunksize=chunksize, low_memory=False):
        ch = ch.assign(_key=rng.random(len(ch)))
        best = ch if best is None else pd.concat([best, ch], ignore_index=True)
        if len(best) > n:
            best = best.nsmallest(n, '_key')
    return best.drop(columns='_key').reset_index(drop=True)


# =========================================================== CIC-IoT 2023
def load_ciciot2023(zip_path, cache_dir, mode='fast', rows_per_file=20000,
                    natural_fraction=0.03, extra_per_class=20000, seed=42, min_rows=30, log=print,
                    sample='first', sample_seed=0):
    """sample='first': first rows_per_file rows of each file (Phase 1); 'random': rows_per_file rows drawn
    uniformly at random from the whole file (E20; one full pass over the data, then cached).
    Returns (df, df_extra). df = natural sample (to be split); df_extra = extra real rows for
    training only (enriched mode; empty in fast mode). Exact duplicates removed (as in Phase 1)."""
    tag = (f'ciciot_fast_{rows_per_file}' if mode == 'fast'
           else f'ciciot_enriched_{natural_fraction}_{extra_per_class}_{seed}')
    if mode == 'fast' and sample == 'random':
        tag = f'ciciot_random_{rows_per_file}_{sample_seed}'
    cache = os.path.join(cache_dir, tag + '.pkl')
    if os.path.exists(cache):
        log(f"CIC-IoT 2023: loaded cache {os.path.basename(cache)}")
        return joblib.load(cache)

    t0 = time.time()
    with zipfile.ZipFile(zip_path) as z:
        files = sorted(f for f in z.namelist() if f.lower().endswith('.csv'))
        if mode == 'fast':
            parts = []
            for i, f in enumerate(files, 1):
                with z.open(f) as fh:
                    if sample == 'random':
                        parts.append(random_rows(fh, rows_per_file, sample_seed * 100003 + i))
                        el = time.time() - t0
                        log(f"  CIC-IoT 2023 random rows: file {i}/{len(files)}  {el/60:.1f} min "
                            f"(~{el/i*(len(files)-i)/60:.0f} min left)")
                    else:
                        parts.append(pd.read_csv(fh, nrows=rows_per_file, low_memory=False))
            df = pd.concat(parts, ignore_index=True); df_extra = df.iloc[0:0].copy()
        else:
            rng = np.random.default_rng(seed)
            nat, extra, n_extra, total = [], [], Counter(), 0
            for i, f in enumerate(files, 1):
                with z.open(f) as fh:
                    for ch in pd.read_csv(fh, chunksize=250000, low_memory=False):
                        ch[LABEL] = ch[LABEL].astype(str).str.strip().str.upper()
                        total += len(ch)
                        m = rng.random(len(ch)) < natural_fraction
                        nat.append(ch[m]); rest = ch[~m]
                        quota = rest[LABEL].map(lambda c: extra_per_class - n_extra[c])
                        take = rest[rest.groupby(LABEL).cumcount() < quota]
                        if len(take):
                            extra.append(take); n_extra.update(take[LABEL].value_counts().to_dict())
                el = time.time() - t0
                log(f"  CIC-IoT 2023 file {i}/{len(files)}  rows {total:,}  {el/60:.1f} min "
                    f"(~{el/i*(len(files)-i)/60:.0f} min left)")
            df = pd.concat(nat, ignore_index=True)
            df_extra = pd.concat(extra, ignore_index=True) if extra else df.iloc[0:0].copy()

    colmap = canonical_columns(df.columns)
    keep = list(colmap) + [LABEL]
    df = _clean(df[keep].rename(columns=colmap))
    df_extra = _clean(df_extra[keep].rename(columns=colmap)) if len(df_extra) else df.iloc[0:0].copy()

    n0 = len(df)
    df = df.drop_duplicates(ignore_index=True)
    log(f"CIC-IoT 2023: removed {n0-len(df):,} duplicate rows ({(n0-len(df))/max(n0,1):.2%})")
    if len(df_extra):
        both = pd.concat([df, df_extra], ignore_index=True)
        df_extra = df_extra[~both.duplicated(keep='first').to_numpy()[len(df):]].reset_index(drop=True)
        df_extra = df_extra.drop_duplicates(ignore_index=True)
    small = [c for c, n in df[LABEL].value_counts().items() if n < min_rows]
    if small:
        log(f"CIC-IoT 2023: dropped classes with < {min_rows} rows: {small}")
        df = df[~df[LABEL].isin(small)].reset_index(drop=True)
        df_extra = df_extra[~df_extra[LABEL].isin(small)].reset_index(drop=True)
    log(f"CIC-IoT 2023: {len(df):,} rows (+{len(df_extra):,} extra training rows), "
        f"{df[LABEL].nunique()} classes, {len(colmap)} features, {time.time()-t0:.0f}s")
    joblib.dump((df, df_extra), cache, compress=3)
    return df, df_extra


# =========================================================== CIC-IoMT 2024
def ciciomt_label_from_filename(path):
    """'TCP_IP-DDoS-SYN3_train.pcap.csv' -> 'DDOS-SYN_FLOOD' (CIC-IoT 2023 naming). None if unknown."""
    n = os.path.basename(path).lower()
    n = re.sub(r'(\.pcap)?\.csv$', '', n)
    n = re.sub(r'[_\-\s]*(train|test)$', '', n)
    n = re.sub(r'\d+$', '', n)
    n = re.sub(r'[\-\s]+', '_', n).strip('_')
    if 'benign' in n:
        return 'BENIGN'
    if 'arp' in n and 'spoof' in n:
        return 'MITM-ARPSPOOFING'
    if n.startswith('mqtt'):
        rest = n[4:].strip('_')
        rest = re.sub(r'^(ddos|dos)_', lambda m: m.group(1) + '-', rest)
        return 'MQTT-' + rest.upper()
    if 'recon' in n:
        if 'vul' in n:   return 'VULNERABILITYSCAN'
        if 'ping' in n:  return 'RECON-PINGSWEEP'
        if 'port' in n:  return 'RECON-PORTSCAN'
        if 'os' in n:    return 'RECON-OSSCAN'
        return None
    m = re.search(r'(^|_)(ddos|dos)_(icmp|syn|tcp|udp)', n)
    if m:
        return f"{m.group(2).upper()}-{m.group(3).upper()}_FLOOD"
    return None


def scan_ciciomt2024(folder, min_shared=30):
    """Lists CSV files, their mapped label, split and number of matching features (no data loaded)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, '**', '*.csv'), recursive=True)):
        try:
            cols = pd.read_csv(f, nrows=0).columns
        except Exception:
            continue
        parts = [p.lower() for p in os.path.normpath(f).split(os.sep)]
        split = 'test' if ('test' in parts or re.search(r'test(\.pcap)?\.csv$', f.lower())) else 'train'
        rows.append({'file': os.path.relpath(f, folder), 'label': ciciomt_label_from_filename(f),
                     'split': split, 'shared_features': len(canonical_columns(cols)),
                     'usable': len(canonical_columns(cols)) >= min_shared})
    return pd.DataFrame(rows)


def load_ciciomt2024(folder, cache_dir, rows_per_file=20000, min_rows=30, log=print, sample='first', sample_seed=0):
    """sample='first' (default) or 'random' (rows drawn uniformly from the whole file, E20).
    Returns (train_df, test_df) using the official train/test folders. Duplicates are removed
    within each split, and test rows identical to a training row are removed (no leakage)."""
    cache = os.path.join(cache_dir, f'ciciomt_{rows_per_file}.pkl' if sample == 'first'
                         else f'ciciomt_random_{rows_per_file}_{sample_seed}.pkl')
    if os.path.exists(cache):
        log(f"CIC-IoMT 2024: loaded cache {os.path.basename(cache)}")
        return joblib.load(cache)
    t0 = time.time()
    files = scan_ciciomt2024(folder)
    if files.empty:
        raise FileNotFoundError(f"No CSV files found under {folder}")
    unknown = files[files.usable & files.label.isna()]
    if len(unknown):
        raise ValueError("Could not map these file names to an attack label (send them to be added):\n"
                         + "\n".join(unknown.file))
    parts = {'train': [], 'test': []}
    usable = files[files.usable]
    for i, (_, r) in enumerate(usable.iterrows(), 1):
        if sample == 'random':
            d = random_rows(os.path.join(folder, r.file), rows_per_file, sample_seed * 100003 + i)
            if i % 10 == 0 or i == len(usable):
                log(f"  CIC-IoMT 2024 random rows: file {i}/{len(usable)}  {(time.time()-t0)/60:.1f} min")
        else:
            d = pd.read_csv(os.path.join(folder, r.file), nrows=rows_per_file, low_memory=False)
        cm = canonical_columns(d.columns)
        d = d[list(cm)].rename(columns=cm)
        d[LABEL] = r.label
        parts[r.split].append(d)
    out = []
    for s in ('train', 'test'):
        d = _clean(pd.concat(parts[s], ignore_index=True)) if parts[s] else None
        if d is not None:
            n0 = len(d); d = d.drop_duplicates(ignore_index=True)
            log(f"CIC-IoMT 2024 {s}: removed {n0-len(d):,} duplicate rows ({(n0-len(d))/max(n0,1):.2%})")
        out.append(d)
    tr, te = out
    if te is None:                                     # no official test folder -> 80/20 split
        from sklearn.model_selection import train_test_split
        tr, te = train_test_split(tr, test_size=0.2, stratify=tr[LABEL], random_state=42)
        tr, te = tr.reset_index(drop=True), te.reset_index(drop=True)
        log("CIC-IoMT 2024: no test folder found -> stratified 80/20 split")
    both = pd.concat([tr, te], ignore_index=True)
    leak = both.duplicated(keep='first').to_numpy()[len(tr):]
    te = te[~leak].reset_index(drop=True)
    log(f"CIC-IoMT 2024: removed {leak.sum():,} test rows identical to a training row")
    small = [c for c, n in tr[LABEL].value_counts().items() if n < min_rows]
    if small:
        log(f"CIC-IoMT 2024: dropped classes with < {min_rows} training rows: {small}")
        tr = tr[~tr[LABEL].isin(small)].reset_index(drop=True); te = te[~te[LABEL].isin(small)].reset_index(drop=True)
    log(f"CIC-IoMT 2024: train {len(tr):,} / test {len(te):,} rows, {tr[LABEL].nunique()} classes, "
        f"{time.time()-t0:.0f}s")
    joblib.dump((tr, te), cache, compress=3)
    return tr, te



# =========================================================== CIC IoT-DIAD 2024 (CICFlowMeter flows)
# DIAD is produced by a DIFFERENT feature extractor (CICFlowMeter bidirectional flows, 84 features) than
# CIC-IoT 2023 / CIC-IoMT 2024 (packet-window features). Features are mapped to the canonical names by
# meaning; three canonical features have no counterpart (Time_To_Live, ARP, LLC) and stay missing.
_DIAD_TECH = {'ACKFRAGMENTATION': 'ACK_FRAGMENTATION', 'ICMPFLOOD': 'ICMP_FLOOD', 'HTTPFLOOD': 'HTTP_FLOOD',
              'ICMPFRAGMENTATION': 'ICMP_FRAGMENTATION', 'PSHACKFLOOD': 'PSHACK_FLOOD',
              'RSTFINFLOOD': 'RSTFINFLOOD', 'SYNFLOOD': 'SYN_FLOOD', 'SLOWLORIS': 'SLOWLORIS',
              'SYNONYMOUSIPFLOOD': 'SYNONYMOUSIP_FLOOD', 'TCPFLOOD': 'TCP_FLOOD', 'UDPFLOOD': 'UDP_FLOOD',
              'UDPFRAGMENTATION': 'UDP_FRAGMENTATION'}
DIAD_SKIP = {'BRUTEFORCE', 'WEBBASED', 'MIRAI'}      # families not used (not shared with the other datasets)


def diad_label_from_path(rel_path):
    """'DDoS/DDoS-SYN_Flood/x.csv' -> 'DDOS-SYN_FLOOD' (CIC-IoT 2023 naming); '' = skip; None = unknown."""
    parts = [p for p in re.split(r'[\\/]', rel_path) if p]
    sq = lambda x: re.sub(r'[^A-Z0-9]', '', x.upper())
    top = sq(parts[0]); sub = sq(parts[1]) if len(parts) > 2 else ''
    if top in DIAD_SKIP:
        return ''
    if top == 'BENIGN':
        return 'BENIGN'
    if top in ('DOS', 'DDOS'):
        tech = _DIAD_TECH.get(re.sub(r'^D?DOS', '', sub))
        return f'{top}-{tech}' if tech else None
    if top == 'RECON':
        if 'VUL' in sub:   return 'VULNERABILITYSCAN'
        if 'PING' in sub:  return 'RECON-PINGSWEEP'
        if 'PORT' in sub:  return 'RECON-PORTSCAN'
        if 'OS' in sub:    return 'RECON-OSSCAN'
        if 'HOST' in sub:  return 'RECON-HOSTDISCOVERY'
        return None
    if top == 'SPOOFING':
        if 'ARP' in sub:   return 'MITM-ARPSPOOFING'
        if 'DNS' in sub:   return 'DNS_SPOOFING'
        return None
    return None


_PORTS = {'HTTP': [80, 8080], 'HTTPS': [443], 'DNS': [53], 'Telnet': [23], 'SMTP': [25], 'SSH': [22],
          'IRC': [6667, 194], 'DHCP': [67, 68]}
_PROTO = {'TCP': 6, 'UDP': 17, 'ICMP': 1, 'IGMP': 2}


# CICFlowMeter versions name the same column differently; every alias is compared after removing spaces,
# punctuation and case (e.g. 'Total Fwd Packet', 'Total Fwd Packets', 'Tot Fwd Pkts').
_DIAD_ALIASES = {
    'fwd_pkts':   ['Total Fwd Packet', 'Total Fwd Packets', 'Tot Fwd Pkts', 'TotalFwdPackets'],
    'bwd_pkts':   ['Total Bwd packets', 'Total Backward Packets', 'Tot Bwd Pkts', 'Total Bwd Packet'],
    'fwd_len':    ['Total Length of Fwd Packet', 'Total Length of Fwd Packets', 'TotLen Fwd Pkts', 'Fwd Packets Length Total'],
    'bwd_len':    ['Total Length of Bwd Packet', 'Total Length of Bwd Packets', 'TotLen Bwd Pkts', 'Bwd Packets Length Total'],
    'fwd_hdr':    ['Fwd Header Length', 'Fwd Header Len', 'Fwd Header Length.1'],
    'bwd_hdr':    ['Bwd Header Length', 'Bwd Header Len'],
    'protocol':   ['Protocol'],
    'rate':       ['Flow Packets/s', 'Flow Pkts/s'],
    'src_port':   ['Src Port', 'Source Port'],
    'dst_port':   ['Dst Port', 'Destination Port'],
    'pkt_min':    ['Packet Length Min', 'Min Packet Length', 'Pkt Len Min'],
    'pkt_max':    ['Packet Length Max', 'Max Packet Length', 'Pkt Len Max'],
    'pkt_mean':   ['Packet Length Mean', 'Pkt Len Mean'],
    'pkt_std':    ['Packet Length Std', 'Pkt Len Std'],
    'pkt_var':    ['Packet Length Variance', 'Pkt Len Var'],
    'pkt_size':   ['Average Packet Size', 'Pkt Size Avg', 'Avg Packet Size'],
    'iat_mean':   ['Flow IAT Mean'],
}
for _f in ('FIN', 'SYN', 'RST', 'PSH', 'ACK', 'ECE', 'CWR', 'URG'):
    _DIAD_ALIASES[_f.lower() + '_cnt'] = [f'{_f} Flag Count', f'{_f} Flag Cnt']
_DIAD_REQUIRED = ['fwd_pkts', 'bwd_pkts', 'fwd_len', 'bwd_len', 'protocol', 'pkt_mean', 'iat_mean']


def diad_columns(columns):
    """{alias key: real column name} for the columns found; missing keys are absent."""
    norm = lambda x: re.sub(r'[^a-z0-9]', '', str(x).lower())
    have = {norm(c): c for c in columns}
    out = {}
    for key, names in _DIAD_ALIASES.items():
        for n in names:
            if norm(n) in have:
                out[key] = have[norm(n)]; break
    return out


def diad_to_canonical(d):
    """CICFlowMeter columns -> canonical features (mapping by meaning, documented in the README).
    Raises KeyError listing the missing columns if a required column is not found."""
    cols = diad_columns(d.columns)
    missing = [k for k in _DIAD_REQUIRED if k not in cols]
    if missing:
        raise KeyError(f"missing DIAD columns {missing}; file has {list(d.columns)[:12]} ...")
    g = lambda k: (pd.to_numeric(d[cols[k]], errors='coerce') if k in cols
                   else pd.Series(np.nan, index=d.index))
    n_pkts = g('fwd_pkts') + g('bwd_pkts')
    out = pd.DataFrame(index=d.index)
    out['Header_Length'] = g('fwd_hdr') + g('bwd_hdr')
    out['Protocol Type'] = g('protocol')
    out['Time_To_Live'] = np.nan
    out['Rate'] = g('rate')
    for flag in ('fin', 'syn', 'rst', 'psh', 'ack', 'ece', 'cwr'):
        out[f'{flag}_flag_number'] = g(f'{flag}_cnt') / n_pkts.replace(0, np.nan)   # share of packets
    for flag in ('ack', 'syn', 'fin', 'rst'):
        out[f'{flag}_count'] = g(f'{flag}_cnt')
    sport, dport, proto = g('src_port'), g('dst_port'), g('protocol')
    for name, ports in _PORTS.items():
        out[name] = (sport.isin(ports) | dport.isin(ports)).astype('float32')
    for name, num in _PROTO.items():
        out[name] = (proto == num).astype('float32')
    out['ARP'] = np.nan; out['LLC'] = np.nan
    out['IPv'] = 1.0
    out['Tot sum'] = g('fwd_len') + g('bwd_len')
    out['Min'] = g('pkt_min'); out['Max'] = g('pkt_max')
    out['AVG'] = g('pkt_mean'); out['Std'] = g('pkt_std')
    out['Tot size'] = g('pkt_size'); out['IAT'] = g('iat_mean')
    out['Number'] = n_pkts; out['Variance'] = g('pkt_var')
    return out[CANONICAL_FEATURES]


def _diad_rel(name):
    """Zip member or file path -> 'Top/Sub/file.csv'. Accepts real folders and flat names joined with '__'
    (the browser download script saves 'DIAD__DDoS__DDoS-SYN_Flood__file.csv')."""
    rel = name.replace('\\', '/').replace('__', '/')
    parts = [p for p in rel.split('/') if p]
    if parts and parts[0].upper() == 'DIAD':
        parts = parts[1:]
    return '/'.join(parts)


def scan_diad(path):
    """Lists DIAD CSV files in a folder or in a .zip (no data loaded)."""
    rows = []
    if str(path).lower().endswith('.zip'):
        if os.path.exists(path):
            with zipfile.ZipFile(path) as z:
                for n in sorted(z.namelist()):
                    if n.lower().endswith('.csv'):
                        rows.append({'file': n, 'label': diad_label_from_path(_diad_rel(n))})
    else:
        for f in sorted(glob.glob(os.path.join(path, '**', '*.csv'), recursive=True)):
            rel = os.path.relpath(f, path)
            rows.append({'file': rel, 'label': diad_label_from_path(_diad_rel(rel))})
    return pd.DataFrame(rows, columns=['file', 'label'])


def load_diad(path, cache_dir, rows_per_file=20000, min_rows=30, log=print):
    """Returns one natural sample (to be split like CIC-IoT 2023). `path` = folder or .zip. Labels come from
    the folder names; identifiers (Flow ID, IPs, ports, timestamp) are never used as features. Duplicates removed."""
    cache = os.path.join(cache_dir, f'diad_{rows_per_file}.pkl')
    if os.path.exists(cache):
        log(f"CIC IoT-DIAD 2024: loaded cache {os.path.basename(cache)}")
        return joblib.load(cache)
    t0 = time.time()
    files = scan_diad(path)
    if files.empty:
        raise FileNotFoundError(f"No CSV files found in {path}")
    unknown = files[files.label.isna()]
    if len(unknown):
        raise ValueError("Could not map these DIAD files to an attack label (send the folder names):\n"
                         + "\n".join(unknown.file))
    is_zip = str(path).lower().endswith('.zip')
    z = zipfile.ZipFile(path) if is_zip else None
    read = lambda f: pd.read_csv(z.open(f) if is_zip else os.path.join(path, f), nrows=rows_per_file,
                                 low_memory=False, on_bad_lines='skip')
    parts = []
    skipped = []
    for _, r in files[files.label != ''].iterrows():
        try:
            d = diad_to_canonical(read(r.file))
        except Exception as e:                     # unreadable file or unknown column names: report, continue
            skipped.append(f"{r.file}: {e}")
            log(f"  DIAD {r.file}: SKIPPED ({str(e)[:160]})"); continue
        d[LABEL] = r.label
        parts.append(d)
        log(f"  DIAD {r.file}: {len(d):,} rows -> {r.label}")
    if skipped:
        with open(os.path.join(cache_dir, 'diad_skipped_files.txt'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(skipped))
        log(f"CIC IoT-DIAD 2024: {len(skipped)} file(s) skipped, see diad_skipped_files.txt in the cache folder")
    if not parts:
        raise ValueError('No DIAD file could be read')
    if z is not None:
        z.close()
    df = _clean(pd.concat(parts, ignore_index=True))
    n0 = len(df); df = df.drop_duplicates(ignore_index=True)
    log(f"CIC IoT-DIAD 2024: removed {n0-len(df):,} duplicate rows ({(n0-len(df))/max(n0,1):.2%})")
    small = [c for c, n in df[LABEL].value_counts().items() if n < min_rows]
    if small:
        log(f"CIC IoT-DIAD 2024: dropped classes with < {min_rows} rows: {small}")
        df = df[~df[LABEL].isin(small)].reset_index(drop=True)
    log(f"CIC IoT-DIAD 2024: {len(df):,} rows, {df[LABEL].nunique()} classes, {time.time()-t0:.0f}s\n"
        + df[LABEL].value_counts().to_string())
    joblib.dump(df, cache, compress=3)
    return df



# =========================================================== TON_IoT (UNSW Canberra; Zeek connection logs)
# Different lab AND different feature extractor (Zeek conn.log fields). Only features with a clear
# counterpart are mapped; the rest stay missing. Labels: normal, dos, ddos, scanning, mitm (+ attacks not used).
# MITM was produced with Ettercap (ARP spoofing, ICMP redirection, port stealing, DHCP spoofing) and is
# mapped to the ARP-spoofing family.
_TON_LABEL = {'normal': 'BENIGN', 'dos': 'DOS-TON', 'ddos': 'DDOS-TON', 'scanning': 'RECON-SCANNING',
              'mitm': 'MITM-ARPSPOOFING'}
_TON_SERVICE = {'HTTP': ['http'], 'HTTPS': ['ssl'], 'DNS': ['dns'], 'DHCP': ['dhcp'], 'SSH': ['ssh'],
                'SMTP': ['smtp'], 'IRC': ['irc'], 'Telnet': ['telnet']}


def ton_to_canonical(d):
    num = lambda c: pd.to_numeric(d[c], errors='coerce')
    proto = d['proto'].astype(str).str.lower(); service = d['service'].astype(str).str.lower()
    sport, dport = num('src_port'), num('dst_port')
    n_pkts = num('src_pkts') + num('dst_pkts')
    ip_bytes = num('src_ip_bytes') + num('dst_ip_bytes')
    dur = num('duration')
    out = pd.DataFrame(index=d.index, columns=CANONICAL_FEATURES, dtype='float64')
    out['Protocol Type'] = proto.map({'tcp': 6, 'udp': 17, 'icmp': 1})
    for name, num_ in (('TCP', 'tcp'), ('UDP', 'udp'), ('ICMP', 'icmp'), ('IGMP', 'igmp')):
        out[name] = (proto == num_).astype(float)
    for name, svc in _TON_SERVICE.items():
        ports = _PORTS.get(name, [])
        out[name] = (service.isin(svc) | sport.isin(ports) | dport.isin(ports)).astype(float)
    out['IPv'] = 1.0
    out['Number'] = n_pkts
    out['Tot sum'] = ip_bytes
    out['AVG'] = ip_bytes / n_pkts.replace(0, np.nan)
    out['Tot size'] = out['AVG']
    out['Rate'] = n_pkts / dur.replace(0, np.nan)
    out['IAT'] = dur / (n_pkts - 1).clip(lower=1)
    out['Header_Length'] = ((num('src_ip_bytes') - num('src_bytes')).clip(lower=0) +
                            (num('dst_ip_bytes') - num('dst_bytes')).clip(lower=0))
    return out[CANONICAL_FEATURES]


def load_ton(path, cache_dir, min_rows=30, log=print):
    """TON_IoT Train_Test_Network.csv -> canonical features + labels (duplicates removed)."""
    cache = os.path.join(cache_dir, 'ton_iot.pkl')
    if os.path.exists(cache):
        log("TON_IoT: loaded cache ton_iot.pkl")
        return joblib.load(cache)
    t0 = time.time()
    raw = pd.read_csv(path, low_memory=False)
    lab = raw['type'].astype(str).str.strip().str.lower().map(_TON_LABEL)
    raw = raw[lab.notna()]; lab = lab[lab.notna()]
    df = ton_to_canonical(raw); df[LABEL] = lab.values
    df = _clean(df.reset_index(drop=True))
    n0 = len(df); df = df.drop_duplicates(ignore_index=True)
    log(f"TON_IoT: removed {n0-len(df):,} duplicate rows ({(n0-len(df))/max(n0,1):.2%})")
    small = [c for c, n in df[LABEL].value_counts().items() if n < min_rows]
    if small:
        df = df[~df[LABEL].isin(small)].reset_index(drop=True)
    log(f"TON_IoT: {len(df):,} rows, {df[LABEL].nunique()} classes, {time.time()-t0:.0f}s\n"
        + df[LABEL].value_counts().to_string())
    joblib.dump(df, cache, compress=3)
    return df


# =========================================================== label schemes
WEB = {'SQLINJECTION', 'COMMANDINJECTION', 'BACKDOOR_MALWARE', 'UPLOADING_ATTACK', 'XSS', 'BROWSERHIJACKING'}

def family(l):
    if l == 'BENIGN':                                         return 'BENIGN'
    if l.startswith('MQTT-'):                                 return 'MQTT'
    if l.startswith(('DDOS-', 'DOS-')):                       return 'DOS_DDOS'
    if l.startswith('MIRAI-'):                                return 'MIRAI'
    if l.startswith('RECON-') or l == 'VULNERABILITYSCAN':    return 'RECON'
    if 'SPOOFING' in l:                                       return 'SPOOFING'
    if l == 'DICTIONARYBRUTEFORCE':                           return 'BRUTEFORCE'
    if l in WEB:                                              return 'WEB'
    return 'OTHER'

# DoS and DDoS of the same technique merged (Phase 1 finding: not separable per flow)
_TECH = {'SYN_FLOOD': 'SYN_FLOOD', 'SYNONYMOUSIP_FLOOD': 'SYN_FLOOD', 'TCP_FLOOD': 'TCP_FLOOD',
         'UDP_FLOOD': 'UDP_FLOOD', 'ICMP_FLOOD': 'ICMP_FLOOD', 'HTTP_FLOOD': 'HTTP_FLOOD'}

def unified(l):
    """Fine labels shared by both datasets: DoS/DDoS merged per technique (incl. MQTT floods)."""
    m = re.match(r'^(DDOS|DOS)-(.+)$', l)
    if m and m.group(2) in _TECH:
        return _TECH[m.group(2)]
    m = re.match(r'^MQTT-(DDOS|DOS)-(.+)$', l)
    if m:
        return 'MQTT-' + m.group(2)
    return l

def shared4(l):
    """Families present in both datasets. DNS spoofing (CIC-IoT 2023 only) is excluded."""
    f = family(l)
    if f in ('BENIGN', 'DOS_DDOS', 'RECON'):
        return f
    if l == 'MITM-ARPSPOOFING':
        return 'ARP_SPOOFING'
    return None

_SHARED_FINE = {'BENIGN', 'SYN_FLOOD', 'TCP_FLOOD', 'UDP_FLOOD', 'ICMP_FLOOD', 'MITM-ARPSPOOFING',
                'RECON-OSSCAN', 'RECON-PINGSWEEP', 'RECON-PORTSCAN', 'VULNERABILITYSCAN'}

def shared_fine(l):
    """Attack techniques present in both datasets."""
    u = unified(l)
    return u if u in _SHARED_FINE else None

SCHEMES = {
    'shared4':     shared4,
    'shared_fine': shared_fine,
    'binary':      lambda l: 'BENIGN' if l == 'BENIGN' else 'ATTACK',
    'unified':     unified,
    'family':      family,
}


def apply_scheme(df, scheme):
    """Returns (features_df, labels) with rows outside the scheme removed."""
    lab = df[LABEL].map(SCHEMES[scheme])
    keep = lab.notna().to_numpy()
    return df.loc[keep].drop(columns=[LABEL]).reset_index(drop=True), lab[keep].to_numpy(dtype=object)


def split_natural(df, seed, test_size=0.2):
    """Stratified train/test split of a natural sample (CIC-IoT 2023 has no official split)."""
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(np.arange(len(df)), test_size=test_size, stratify=df[LABEL], random_state=seed)
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
