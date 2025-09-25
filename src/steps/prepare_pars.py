import re
import yaml
from pathlib import Path

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k):
        return x

MM_TO_M = 1.0 / 1000.0

# ---------- 基本尺寸（CarSim 常見注釋行，單位多為 mm） ----------
WHEELBASE_PAT    = re.compile(r'#\s*Wheelbase\s*=\s*([0-9.+\-Ee]+)\s*mm', re.I)
FRONT_TRACK_PAT  = re.compile(r'#\s*Front\s+Track\s*=\s*([0-9.+\-Ee]+)\s*mm', re.I)
REAR_TRACK_PAT   = re.compile(r'#\s*Rear\s+Track\s*=\s*([0-9.+\-Ee]+)\s*mm', re.I)
H_CG_SU_PAT      = re.compile(r'\bH[_\-]?CG[_\-]?SU\s+([0-9.+\-Ee]+)\b', re.I)

# ---------- s_r 直接讀取：多種命名/別名/縮寫 ----------
# 註釋式（人類可讀）："# Steering Ratio = 16" / "# Steer ratio = 15.5"
S_R_COMMENT_PATS = [
    re.compile(r'#\s*Steering\s*Ratio\s*=\s*([0-9.+\-Ee]+)\b', re.I),
    re.compile(r'#\s*Steer\s*Ratio\s*=\s*([0-9.+\-Ee]+)\b', re.I),
    re.compile(r'#\s*Steering\s*System\s*Ratio\s*=\s*([0-9.+\-Ee]+)\b', re.I),
]

# 參數式（機讀關鍵字）
S_R_TOKEN_PATS = [
    re.compile(r'\bSTEER(?:ING)?_?RAT(?:IO)?\b\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I),
    re.compile(r'\bRATIO[_\-]?STEER\b\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I),
    re.compile(r'\bSTEERING[_\-]?RATIO\b\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I),
    re.compile(r'\bSTEERING[_\-]?GAIN\b\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I),  # 少見
    # 手輪->路輪比/增益
    re.compile(r'\bHANDWHEEL[_\-]?TO[_\-]?ROADWHEEL[_\-]?(?:RATIO|GAIN)\b\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I),
    re.compile(r'\bSW[_\s\-]*(?:TO|2)[_\s\-]*RW(?:_?(?:RATIO|GAIN))?\b\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I),
]

# ---------- s_r 角度比推導所需（一般兜底） ----------
# 手輪角最大/限制/範圍（deg/rad/°）
HANDWHEEL_ANGLE_MAX_PATS = [
    re.compile(r'\b(?:HANDWHEEL|STEERING\s*WHEEL)\s*(?:ANGLE\s*)?(?:LIMIT|MAX|RANGE)\b\s*[:=]\s*([0-9.+\-Ee]+)\s*(deg|rad|°)?', re.I),
]
# 路輪/前輪轉角最大/限制/範圍（deg/rad/°）
ROADWHEEL_ANGLE_MAX_PATS = [
    re.compile(r'\b(?:FRONT\s*)?(?:STEER|ROAD\s*WHEEL)\s*(?:ANGLE\s*)?(?:LIMIT|MAX|RANGE)\b\s*[:=]\s*([0-9.+\-Ee]+)\s*(deg|rad|°)?', re.I),
]

# ---------- 專用：從 .par 的轉向幾何求 SR（C 因子 + RACK_KIN_TABLE） ----------
RACK_TRAVEL_COEF_PAT = re.compile(r'\bRACK[_\-]?TRAVEL[_\-]?COEFFICIENT\b\s+([0-9.+\-Ee]+)', re.I)  # 可能出現多次
RACK_TRAVEL_UNITS_PAT = re.compile(r'\bSET[_\-]?UNITS[_\-]?TABLE[_\-]?ROW\b\s+RACK[_\-]?TRAVEL[_\-]?TABLE\s+(\w+)', re.I)  # e.g., rev/deg/rad
RACK_KIN_TABLE_BLOCK   = re.compile(r'\bRACK[_\-]?KIN[_\-]?TABLE\b(.*?)(?:(?:\n\s*[A-Z_][A-Z0-9_\-]*\b)|\Z)', re.I | re.S)




def __sanity_range_check(vals: dict):
    """
    对关键参数做物理范围检查，发现异常给出 warning。
    这些范围是宽松经验值，可按你平台调整。
    """
    import math
    L = vals.get('L'); t = vals.get('t'); h = vals.get('h'); s_r = vals.get('s_r')
    if L is not None and not (1.8 <= L <= 4.5):
        print(f'[prepare_pars] Warning: wheelbase L={L:.4f} m looks unusual.')
    if t is not None and not (1.2 <= t <= 2.1):
        print(f'[prepare_pars] Warning: track t={t:.4f} m looks unusual.')
    if h is not None and not (0.25 <= h <= 1.20):
        print(f'[prepare_pars] Warning: CG height h={h:.4f} m looks unusual.')
    if (h is not None) and (t is not None) and (t > 1e-6):
        ht = h / t
        if not (0.10 <= ht <= 0.80):
            print(f'[prepare_pars] Warning: h/t={ht:.3f} looks unusual (h={h:.4f}, t={t:.4f}).')
    if s_r is not None and not (5.0 <= s_r <= 30.0):
        print(f'[prepare_pars] Warning: steering ratio s_r={s_r:.2f} looks unusual.')



def _to_m(val, unit=None):
    """把數值換算到米；無單位時依數值大小猜測 mm→m。"""
    v = float(val)
    if unit:
        u = unit.lower()
        if u in ('mm',):     return v * MM_TO_M
        if u in ('m',):      return v
        if u in ('in','inch'): return v * 0.0254
        if u in ('ft','feet'): return v * 0.3048
    # 無單位：>10 通常是 mm
    return v * MM_TO_M if v > 10 else v

def _to_deg(val, unit=None):
    """把角度換算到度（deg）。"""
    v = float(val)
    if not unit:
        return v  # 默認當 deg
    u = unit.lower()
    if u in ('deg', '°'):
        return v
    if u == 'rad':
        return v * 180.0 / 3.141592653589793
    return v  # 未知單位當 deg

def _first_match(patterns, text, post=lambda m: m.group(1)):
    for p in patterns:
        m = p.search(text)
        if m:
            try:
                return post(m)
            except Exception:
                continue
    return None

def _lin_slope_deg_per_mm_from_rack_table(txt: str):
    """
    從 RACK_KIN_TABLE 估算中位附近的 d(roadwheel_deg)/d(rack_mm)。
    解析逗號分隔資料，自動判斷哪欄是 mm、哪欄是 deg，並回傳 deg/mm 斜率。
    """
    blocks = []
    for m in RACK_KIN_TABLE_BLOCK.finditer(txt):
        blk = m.group(1)
        pairs = []
        for ln in blk.strip().splitlines():
            ln = ln.strip()
            if not ln or ln.upper().startswith('SPLINE'):
                continue
            parts = [p.strip() for p in ln.split(',')]
            if len(parts) >= 2:
                try:
                    a = float(parts[0]); b = float(parts[1])
                    pairs.append((a, b))  # 暫存為 (col1, col2)
                except Exception:
                    continue
        if len(pairs) >= 4:
            blocks.append(pairs)

    if not blocks:
        return None

    def slope_one(pairs):
        a_vals = [a for a, b in pairs]
        b_vals = [b for a, b in pairs]
        ra = (max(a_vals) - min(a_vals))
        rb = (max(b_vals) - min(b_vals))
        a_is_mm = (ra > rb) or (max(abs(max(a_vals)), abs(min(a_vals))) > 50)
        b_is_mm = (rb > ra) or (max(abs(max(b_vals)), abs(min(b_vals))) > 50)

        if a_is_mm and not b_is_mm:
            core = sorted(pairs, key=lambda p: abs(p[0]))[:20]  # x=mm, y=deg
            xs = [p[0] for p in core]; ys = [p[1] for p in core]
        elif b_is_mm and not a_is_mm:
            core = sorted(pairs, key=lambda p: abs(p[1]))[:20]  # x=mm(=col2), y=deg(=col1)
            xs = [p[1] for p in core]; ys = [p[0] for p in core]
        else:
            core = sorted(pairs, key=lambda p: abs(p[0]))[:20]  # 預設 col1=mm, col2=deg
            xs = [p[0] for p in core]; ys = [p[1] for p in core]

        n = float(len(xs))
        sx = sum(xs); sy = sum(ys)
        sxx = sum(x*x for x in xs); sxy = sum(x*y for x, y in zip(xs, ys))
        den = n * sxx - sx * sx
        if abs(den) < 1e-12:
            xs, ys = xs[:2], ys[:2]
            dx = (xs[1] - xs[0]) or 1e-9
            return (ys[1] - ys[0]) / dx
        return (n * sxy - sx * sy) / den  # deg/mm

    slopes = [slope_one(p) for p in blocks if p]
    slopes = [s for s in slopes if s is not None]
    return sum(slopes) / len(slopes) if slopes else None

def _select_c_mm_per_unit_and_unit(txt: str):
    """
    挑出正確的 RACK_TRAVEL_COEFFICIENT 及其單位：
    1) 先找 `SET_UNITS_TABLE_ROW RACK_TRAVEL_TABLE <unit>` 的位置；
    2) 優先用該行之後最近的係數；若沒有，就用該行之前最近的；
    3) 若都沒有單位行，挑 1~500 區間中絕對值最大的那個。
    回傳 (C_mm_per_unit, unit_str or None)
    """
    coeffs = [(m.start(), float(m.group(1)))
              for m in re.finditer(r'\bRACK[_\-]?TRAVEL[_\-]?COEFFICIENT\b\s+([0-9.+\-Ee]+)', txt, flags=re.I)]
    um = RACK_TRAVEL_UNITS_PAT.search(txt)
    units = um.group(1).strip().lower() if um else None
    upos = um.start() if um else None

    if not coeffs:
        return None, units
    if upos is not None:
        after = [(pos, val) for pos, val in coeffs if pos > upos]
        before = [(pos, val) for pos, val in coeffs if pos <= upos]
        if after:
            return sorted(after, key=lambda t: t[0])[0][1], units
        if before:
            return sorted(before, key=lambda t: -t[0])[0][1], units

    plausible = [(pos, val) for pos, val in coeffs if 1.0 <= abs(val) <= 500.0]
    if plausible:
        return max(plausible, key=lambda t: abs(t[1]))[1], units
    return coeffs[-1][1], units

def _derive_sr_from_rack(txt: str):
    """
    用 RACK_TRAVEL_COEFFICIENT 與 RACK_KIN_TABLE 斜率 (deg/mm) 求 SR。
      - 單位為 rev： SR = 360 / (slope_deg_per_mm * C_mm_per_rev)
      - 單位為 deg： SR = 1 / (slope_deg_per_mm * C_mm_per_deg)
      - 單位為 rad： SR = (180/pi) / (slope_deg_per_mm * C_mm_per_rad)
    """
    slope = _lin_slope_deg_per_mm_from_rack_table(txt)
    if slope is None or abs(slope) < 1e-12:
        return None

    C, unit = _select_c_mm_per_unit_and_unit(txt)
    if C is None or abs(C) < 1e-12:
        return None

    u = (unit or 'rev').lower()
    if u.startswith('rev'):
        road_per_turn = slope * C  # deg/turn
        return abs(360.0 / road_per_turn)
    if u in ('deg', 'degree', 'degrees'):
        road_per_deg = slope * C
        return abs(1.0 / road_per_deg)
    if u in ('rad', 'radian', 'radians'):
        import math
        road_per_rad = slope * C
        return abs((180.0 / math.pi) / road_per_rad)

    # 不識別單位時，預設當 rev
    road_per_turn = slope * C
    return abs(360.0 / road_per_turn)

def _parse_par_file(path: Path):
    """
    解析 CarSim .par：抽取 L(軸距, m), t(輪距, m), h(CG 高, m), s_r(轉向比, 無單位)。
    s_r 先直接讀常見欄位；讀不到則：
      (A) 從 RACK_TRAVEL_COEFFICIENT + RACK_KIN_TABLE 線性化求得（推薦）
      (B) 仍無則以「手輪角最大 / 路輪角最大」推導（兜底）
    """
    txt = path.read_text(encoding='utf-8', errors='ignore')
    res = {}

    # --- 尺寸（mm 註釋優先） ---
    m = WHEELBASE_PAT.search(txt)
    if m: res['L'] = float(m.group(1)) * MM_TO_M
    m = FRONT_TRACK_PAT.search(txt)
    if m: res['t_front'] = float(m.group(1)) * MM_TO_M
    m = REAR_TRACK_PAT.search(txt)
    if m: res['t_rear'] = float(m.group(1)) * MM_TO_M
    m = H_CG_SU_PAT.search(txt)
    if m: res['h'] = float(m.group(1)) * MM_TO_M

    if 't_front' in res and 't_rear' in res:
        res['t'] = 0.5 * (res['t_front'] + res['t_rear'])
    elif 't_front' in res:
        res['t'] = res['t_front']
    elif 't_rear' in res:
        res['t'] = res['t_rear']

    # --- 備援（SI / token） ---
    GENERIC_PATS = {
        'L': [re.compile(r'Wheelbase\s*[:=]\s*([0-9.+\-Ee]+)\s*m', re.I),
              re.compile(r'\bWB\s*[:=]\s*([0-9.+\-Ee]+)\b', re.I)],
        't': [re.compile(r'(?:Front\s+Track|Track\s+Width|Track)\s*[:=]\s*([0-9.+\-Ee]+)\s*m', re.I),
              re.compile(r'\bL[_\-]?TRACK\s+([0-9.+\-Ee]+)\b', re.I)],
        'h': [re.compile(r'(?:CG\s*height|CG\s*Z|C\.G\.\s*height)\s*[:=]\s*([0-9.+\-Ee]+)\s*m', re.I),
              re.compile(r'\bH[_\-]?CG[_\-]?SU\s+([0-9.+\-Ee]+)\b', re.I)],
    }
    if 'L' not in res:
        v = _first_match(GENERIC_PATS['L'], txt, post=lambda m: float(m.group(1)))
        if v is not None: res['L'] = v
    if 't' not in res:
        v = _first_match(GENERIC_PATS['t'], txt, post=lambda m: float(m.group(1)))
        if v is not None:
            res['t'] = v if v < 5 else v * MM_TO_M
    if 'h' not in res:
        v = _first_match(GENERIC_PATS['h'], txt, post=lambda m: float(m.group(1)))
        if v is not None:
            res['h'] = v if v < 5 else v * MM_TO_M

    # --- s_r 直接讀（多種寫法） ---
    s_r = _first_match(S_R_COMMENT_PATS, txt, post=lambda m: float(m.group(1)))
    if s_r is None:
        s_r = _first_match(S_R_TOKEN_PATS, txt, post=lambda m: float(m.group(1)))

    # --- (A) s_r：從 RACK 幾何與係數線性化推導 ---
    if s_r is None:
        sr_rack = _derive_sr_from_rack(txt)
        if sr_rack is not None:
            s_r = sr_rack
            if not (5.0 <= s_r <= 30.0):
                print(f'[prepare_pars] Warning: rack-derived s_r={s_r:.2f} looks unusual.')

    # --- (B) s_r：角度上限兜底 ---
    if s_r is None:
        hw = _first_match(HANDWHEEL_ANGLE_MAX_PATS, txt, post=lambda m: _to_deg(m.group(1), m.group(2)))
        rw = _first_match(ROADWHEEL_ANGLE_MAX_PATS,  txt, post=lambda m: _to_deg(m.group(1), m.group(2)))
        if hw and rw and abs(rw) > 1e-6:
            s_r = abs(hw / rw)
            if not (5.0 <= s_r <= 30.0):
                print(f'[prepare_pars] Warning: derived s_r={s_r:.2f} (from HW={hw}deg, RW={rw}deg) looks unusual.')

    if s_r is not None:
        res['s_r'] = float(s_r)

    return res

def prepare_pars(root: Path, cfg: dict):
    """
    解析 Carsim .par，抽取 L/t/h/s_r（SI 单位），并写入 config/vehicle_params.yaml。

    变更点：
    - 始终以 SI 单位（m；s_r 无量纲）写入 YAML；
    - 在 YAML 中增加 units 与 unit_version 标注；
    - 提供 force_overwrite 开关（cfg['force_overwrite_pars']=True 时无条件覆盖）；
    - 落盘 t_front/t_rear 供追溯，但下游统一使用 t（平均轮距）；
    - 落盘 source 字段，记录各条目的解析来源（comment_mm/generic_m/rack/angle_fallback 等）。
    """
    data_par = (root / 'data' / 'par')
    vp_yaml  = (root / 'config' / 'vehicle_params.yaml')
    params   = yaml.safe_load(vp_yaml.read_text(encoding='utf-8'))
    vehicles = params.get('vehicles', {})

    # 可从 cfg 控制是否强制覆盖已有值
    force_overwrite = bool(cfg.get('force_overwrite_pars', False))

    # 你现有的名称映射保留（如需）
    name_map = {
        'vehicle_1': 'C-Class, Hatchback',
        'vehicle_2': 'B-Class, Hatchback',
        'vehicle_3': 'European Van',
    }

    updated = False
    L_pool = []  # 用于最后计算 L0（数据集中位数），写入 YAML 顶层

    for vid, meta in tqdm(vehicles.items(), desc='Parsing CarSim .par'):
        preferred = meta.get('par_file') or meta.get('name') or name_map.get(vid)

        if not preferred:
            print(f'[prepare_pars] Warning: no par_file/name mapping for {vid}.')
            continue

        candidate = None
        for p in data_par.glob('*.par'):
            if p.name == preferred or p.name.startswith(preferred):
                candidate = p
                break
        if not candidate:
            print(f'[prepare_pars] Warning: .par not found for {vid} ({preferred}).')
            continue

        vals = _parse_par_file(candidate)  # 已经把长度转成 m，s_r 无量纲
        if not vals:
            print(f'[prepare_pars] Warning: parsed nothing from {candidate.name}.')
            continue

        # 如果 parse 出来只有前/后轮距，取平均作为 t（和你原始逻辑一致）
        if 't' not in vals:
            tf = vals.get('t_front'); tr = vals.get('t_rear')
            if tf is not None and tr is not None:
                vals['t'] = 0.5 * (tf + tr)
            elif tf is not None:
                vals['t'] = tf
            elif tr is not None:
                vals['t'] = tr

        # 基于宽松物理范围做 sanity check（不拦截，仅告警）
        __sanity_range_check(vals)

        # 写回 YAML：SI 单位；可选择性覆盖
        vslot = params['vehicles'].setdefault(vid, {})
        srcmap = vslot.setdefault('source', {})  # 记录来源
        # 逐字段策略：如果 force_overwrite=True 或原值为 None，则覆盖
        for key in ('L', 't_front', 't_rear', 't', 'h', 's_r'):
            if key in vals and (force_overwrite or (vslot.get(key) is None)):
                vslot[key] = float(vals[key])
                srcmap[key] = srcmap.get(key, 'parsed')  # 简单标注；如需更细可在 _parse_par_file 内加

        # 记录 par 文件名（覆盖成当前文件）
        vslot['par_file'] = candidate.name

        # 落入池子求 L0（中位）
        if vslot.get('L') is not None:
            L_pool.append(float(vslot['L']))

        # 打印摘要（四位小数）
        print(f"[prepare_pars] {vid:<10} <- {candidate.name} | "
              f"L={vslot.get('L'):.4f} m, t={vslot.get('t'):.4f} m, "
              f"h={vslot.get('h'):.4f} m, s_r={vslot.get('s_r'):.2f}")

        updated = True

    # 顶层单位标注与版本印章
    params.setdefault('units', {'L': 'm', 't': 'm', 't_front': 'm', 't_rear': 'm', 'h': 'm', 's_r': '-'})
    params['unit_version'] = 1  # 未来如有调整可+1，作为一致性“印章”

    # 写入 L0（wheelbase 中位数），供 yaw-consistency 容差用
    if L_pool:
        # L_pool_sorted = sorted(L_pool)
        # mid = len(L_pool_sorted) // 2
        # L0 = (L_pool_sorted[mid] if len(L_pool_sorted) % 2 == 1
        #       else 0.5 * (L_pool_sorted[mid-1] + L_pool_sorted[mid]))
        # params['stats'] = params.get('stats', {})
        # params['stats']['wheelbase_median_L0_m'] = float(L0)
    # 写入 L0（wheelbase 中位数），使用平均值
        L0 = float(sum(L_pool) / len(L_pool))
        params['stats'] = params.get('stats', {})
        params['stats']['wheelbase_median_L0_m'] = L0

    if updated:
        vp_yaml.write_text(yaml.safe_dump(params, sort_keys=False), encoding='utf-8')
        print(f'[prepare_pars] Updated {vp_yaml}.')
    else:
        print(f'[prepare_pars] No updates to {vp_yaml}.')

