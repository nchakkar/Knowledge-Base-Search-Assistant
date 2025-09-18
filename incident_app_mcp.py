import sys
sys.modules["torch.classes"] = None

import os, json, socket, time
import pandas as pd
import numpy as np
import faiss
import streamlit as st
import streamlit_authenticator as stauth
import streamlit.components.v1 as components
from sentence_transformers import SentenceTransformer
from datetime import datetime
from rank_bm25 import BM25Okapi

# Optional auto-refresh support
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

# ---------------- CONFIG ----------------
UPLOADS_DIR = "uploads"
META_FILE = "incident_metadata.csv"
FAISS_FILE = "incident_index.faiss"  # persisted index for "ALL COLUMNS" search
EMBS_FILE = "incident_embs.npy"
TOP_K = 5
MIN_SIM_THRESHOLD = 0.30
MCP_HOST = "127.0.0.1"
MCP_PORT = 8080

os.makedirs(UPLOADS_DIR, exist_ok=True)

# ---------------- PAGE ----------------
st.set_page_config(page_title="RCA KB Assistant", page_icon="🛠", layout="wide")

with st.sidebar:
    st.image(r"C:\Users\akhande2\Downloads\KBA\team_logo.png", use_container_width=True)
    st.image(r"C:\Users\akhande2\Downloads\KBA\tool_logo.png", use_container_width=True)

# ---------------- AUTH ----------------
credentials = {
    "usernames": {
        "admin": {"email": "admin@test.com", "name": "Administrator", "password": "$2b$12$5l4AkSdnbpKEQd2.qX8jJe5LXas4rybT8kkIU.M68sdX0Il.RXa8u"},
        "user": {"email": "user@test.com", "name": "Standard User", "password": "$2b$12$xXXaZc2gz3.MgAh7EybSQuImNQE.0bCjaNXbEppMK5QavjWFRi0Iy"}
    }
}
authenticator = stauth.Authenticate(
    credentials, cookie_name="incident_cookie", key="incident_key", cookie_expiry_days=1
)

# Big bold banner on login page
if "authentication_status" not in st.session_state or st.session_state["authentication_status"] is None or st.session_state["authentication_status"] is False:
    st.markdown(
        "<div style='text-align:center; font-weight:800; font-size:42px; margin:10px 0 20px;'>Knowledge Base Assistant</div>",
        unsafe_allow_html=True
    )

authenticator.login(location="main")

# ---------------- MCP CONNECTION CHECK ----------------
def check_mcp_connection():
    try:
        sock = socket.create_connection((MCP_HOST, MCP_PORT), timeout=0.5)
        sock.close()
        return True
    except Exception:
        return False

if "mcp_connected_since" not in st.session_state:
    st.session_state["mcp_connected_since"] = None

with st.sidebar:
    mcp_online = check_mcp_connection()
    if mcp_online:
        if st.session_state["mcp_connected_since"] is None:
            st.session_state["mcp_connected_since"] = time.time()
        start_ms = int(st.session_state["mcp_connected_since"] * 1000)
        components.html(f"""
            <div style="font-weight:600;">🟢 MCP Connected — <span id="mcp-uptime"></span></div>
            <script>
              const startMs = {start_ms};
              function fmt(ms) {{
                const sec = Math.floor(ms / 1000);
                const m = Math.floor(sec / 60);
                const s = sec % 60;
                const pad = (n) => n.toString().padStart(2, '0');
                document.getElementById('mcp-uptime').textContent = `${{m}}m ${{pad(s)}}s`;
              }}
              fmt(Date.now() - startMs);
              setInterval(() => fmt(Date.now() - startMs), 1000);
            </script>
        """, height=36)
    else:
        st.markdown("**🔴 MCP Disconnected**")
        st.warning(f"MCP not reachable at http://{MCP_HOST}:{MCP_PORT}")
        st.session_state["mcp_connected_since"] = None

# ---------------- REFRESH CONTROLS (Sidebar) ----------------
with st.sidebar:
    st.markdown("### 🔄 Refresh Controls")
    if "auto_refresh_upload" not in st.session_state:
        st.session_state["auto_refresh_upload"] = False
    if "auto_refresh_manage" not in st.session_state:
        st.session_state["auto_refresh_manage"] = False
    if "auto_refresh_interval" not in st.session_state:
        st.session_state["auto_refresh_interval"] = 15

    st.checkbox("Auto-refresh Upload tab", key="auto_refresh_upload")
    st.checkbox("Auto-refresh Manage KB tab", key="auto_refresh_manage")
    st.number_input(
        "Interval (seconds)", min_value=5, max_value=300, step=5, key="auto_refresh_interval"
    )

    if (st.session_state["auto_refresh_upload"] or st.session_state["auto_refresh_manage"]) and st_autorefresh is None:
        st.warning("Install 'streamlit-autorefresh' to enable auto-refresh: pip install streamlit-autorefresh")

if st_autorefresh is not None and (st.session_state["auto_refresh_upload"] or st.session_state["auto_refresh_manage"]):
    st_autorefresh(
        interval=int(st.session_state["auto_refresh_interval"]) * 1000,
        key="global_auto_refresh_tick"
    )

# ---------------- HELPERS ----------------
def load_metadata():
    if os.path.exists(META_FILE):
        return pd.read_csv(META_FILE)
    return pd.DataFrame(columns=[
        "incident_id","incident_title","incident_description","root_cause","resolution",
        "incident_severity","service_impact","source_file","added_at"
    ])

def save_metadata(df):
    df.to_csv(META_FILE, index=False)

@st.cache_resource
def load_embedding_model(local_path):
    return SentenceTransformer(local_path)

def get_searchable_columns(meta: pd.DataFrame):
    # Allow search over all columns except pure identifiers/timestamps.
    exclude = {"incident_id", "added_at"}
    return [c for c in meta.columns if c not in exclude]

def build_texts_for_fields(meta: pd.DataFrame, fields: list[str]) -> list[str]:
    if meta.empty:
        return []
    safe_fields = [f for f in fields if f in meta.columns]
    if not safe_fields:
        return [""] * len(meta)
    cols = meta[safe_fields].copy()
    for c in safe_fields:
        cols[c] = cols[c].astype(str).replace("nan", "", regex=False)
    texts = cols.apply(lambda r: " | ".join([v for v in r.values if isinstance(v, str) and v.strip()]), axis=1).tolist()
    return texts

def build_faiss_index_from_texts(emb_model, texts):
    if not texts:
        return None, None
    embs = emb_model.encode(texts, convert_to_numpy=True)
    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs.astype("float32"))
    faiss.write_index(index, FAISS_FILE)
    np.save(EMBS_FILE, embs.astype("float32"))
    return index, embs

def load_faiss_if_exists():
    if os.path.exists(FAISS_FILE) and os.path.exists(EMBS_FILE):
        try:
            return faiss.read_index(FAISS_FILE), np.load(EMBS_FILE)
        except Exception:
            return None, None
    return None, None

def hybrid_search(user_query, metadata, embed_model, persisted_idx, persisted_embs, k, min_sim, fields, all_fields):
    # Decide whether to use persisted ALL-FIELDS index or build a fresh one for the selected subset.
    fields = fields or all_fields
    use_persisted = (set(fields) == set(all_fields)) and (persisted_idx is not None) and (persisted_embs is not None)

    if use_persisted:
        texts = build_texts_for_fields(metadata, all_fields)
        doc_embs = persisted_embs  # L2-normalized
        idx = persisted_idx
    else:
        texts = build_texts_for_fields(metadata, fields)
        if not texts:
            return pd.DataFrame()
        doc_embs = embed_model.encode(texts, convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(doc_embs)
        idx = faiss.IndexFlatIP(doc_embs.shape[1])
        idx.add(doc_embs)

    # BM25 keyword scores over the same texts
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)
    keyword_scores = bm25.get_scores((user_query or "").lower().split()) if (user_query or "").strip() else np.zeros(len(texts))

    # Semantic similarity for the query
    qvec = embed_model.encode([user_query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(qvec)
    topk = min(int(k), len(texts)) if len(texts) > 0 else 0
    if topk <= 0:
        return pd.DataFrame()
    D, I = idx.search(qvec, topk)

    max_kw = float(np.max(keyword_scores)) if len(keyword_scores) and np.max(keyword_scores) > 0 else 1.0

    # Build dynamic result rows from original metadata row, plus scores
    rows = []
    for pos in list(I[0]):
        if 0 <= pos < len(metadata):
            sim = float(np.dot(qvec[0], doc_embs[pos]))  # cosine because vectors are normalized
            kw_score = float(keyword_scores[pos] / max_kw) if max_kw > 0 else 0.0
            hybrid_score = sim * 0.6 + kw_score * 0.4
            if sim >= min_sim or kw_score > 0:
                base = metadata.iloc[pos].to_dict()
                base["Semantic"] = round(sim, 3)
                base["Keyword"] = round(kw_score, 3)
                base["Hybrid"] = round(hybrid_score, 3)
                rows.append(base)

    if not rows:
        return pd.DataFrame()

    # Sort by Hybrid desc
    df = pd.DataFrame(rows)
    if "Hybrid" in df.columns:
        df = df.sort_values("Hybrid", ascending=False)
    # Ensure incident_id stays first if present
    cols = df.columns.tolist()
    if "incident_id" in cols:
        cols = ["incident_id"] + [c for c in cols if c != "incident_id"]
        df = df[cols]
    return df

def do_rerun():
    try:
        st.rerun()
    except Exception:
        st.experimental_rerun()

# ---------------- APP ----------------
if st.session_state["authentication_status"]:
    # Small, contracted banner after login
    st.markdown(
        "<div style='font-weight:800; font-size:18px; margin:4px 0 10px;'>Knowledge Base Assistant</div>",
        unsafe_allow_html=True
    )

    # RBAC
    current_user = st.session_state["username"]
    is_admin = (current_user == "admin")
    if "allow_user_upload" not in st.session_state:
        st.session_state["allow_user_upload"] = False
    if "allow_user_delete" not in st.session_state:
        st.session_state["allow_user_delete"] = False
    if is_admin:
        st.sidebar.markdown("### 🛡 Admin Controls")
        st.session_state["allow_user_upload"] = st.sidebar.checkbox("Allow non-admins to upload", value=False)
        st.session_state["allow_user_delete"] = st.sidebar.checkbox("Allow non-admins to delete", value=False)

    # Sidebar KB count
    meta_for_count = load_metadata()
    st.sidebar.info(f"📂 KB: **{len(meta_for_count)}** incidents")
    authenticator.logout("Logout", "sidebar")

    # Load model and metadata
    embed_model = load_embedding_model(r"C:\Users\akhande2\all-mpnet-base-v2")
    metadata = load_metadata()

    # Build/load persisted ALL-COLUMNS index
    all_fields = get_searchable_columns(metadata)
    texts_all = build_texts_for_fields(metadata, all_fields) if not metadata.empty else []

    faiss_index, stored_embs = (None, None)
    if not metadata.empty:
        faiss_index, stored_embs = load_faiss_if_exists()
        # Validate persisted index matches current KB length; otherwise rebuild
        need_rebuild = (
            (faiss_index is None) or (stored_embs is None) or
            (hasattr(faiss_index, "ntotal") and faiss_index.ntotal != len(texts_all)) or
            (isinstance(stored_embs, np.ndarray) and stored_embs.shape[0] != len(texts_all))
        )
        if need_rebuild:
            faiss_index, stored_embs = build_faiss_index_from_texts(embed_model, texts_all)

    # Persist search results across reruns
    if "search_results_df" not in st.session_state:
        st.session_state["search_results_df"] = None

    tab_search, tab_upload, tab_manage = st.tabs(["🔍 Search", "📂 Upload / Quick Note", "🧰 Manage KB"])

    # SEARCH TAB
    with tab_search:
        st.header("Search KB")

        # Dynamic field selection based on current KB columns
        available_fields = all_fields[:]  # defaults to all searchable columns
        selected_fields = st.multiselect(
            "Fields to search (defaults to all current KB columns):",
            options=available_fields,
            default=available_fields
        )

        user_query = st.text_area("Enter keywords or a query sentence")
        k = st.number_input("Top-K", 1, 20, TOP_K)
        min_sim = st.slider("Min semantic similarity", 0.0, 1.0, MIN_SIM_THRESHOLD)

        col_s = st.columns([1, 1, 6])
        with col_s[0]:
            do_search = st.button("Search", key="btn_search")
        with col_s[1]:
            clear_results = st.button("Clear Results", key="btn_clear_search")

        if do_search:
            if metadata.empty:
                st.warning("KB is empty.")
                st.session_state["search_results_df"] = None
            else:
                df_results = hybrid_search(
                    user_query=user_query,
                    metadata=metadata,
                    embed_model=embed_model,
                    persisted_idx=faiss_index,
                    persisted_embs=stored_embs,
                    k=k,
                    min_sim=min_sim,
                    fields=selected_fields,
                    all_fields=all_fields
                )
                if df_results is not None and not df_results.empty:
                    st.session_state["search_results_df"] = df_results
                else:
                    st.info("No matches found.")
                    st.session_state["search_results_df"] = None

        if clear_results:
            st.session_state["search_results_df"] = None

        if st.session_state["search_results_df"] is not None:
            st.dataframe(st.session_state["search_results_df"], use_container_width=True)

    # UPLOAD TAB
    with tab_upload:
        st.header("Add to KB")

        # Manual refresh button for this tab
        if st.button("Refresh now (Upload)", key="refresh_upload_now"):
            do_rerun()

        if is_admin or st.session_state["allow_user_upload"]:
            uploaded = st.file_uploader("Upload CSV/XLSX", type=["csv", "xlsx"])
            if uploaded:
                df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
                st.dataframe(df.head(), use_container_width=True)

                # Auto-map known columns (optional); any non-mapped columns will be kept as extra cols
                col_map = {}
                mapping_fields = {
                    "incident_title": ["incident_title", "title", "incident name"],
                    "incident_description": ["incident_description", "description", "desc"],
                    "root_cause": ["root_cause", "cause", "rca"],
                    "resolution": ["resolution", "fix", "solution"],
                    "incident_severity": ["incident_severity", "severity", "level"],
                    "service_impact": ["service_impact", "impact"]
                }
                for key, aliases in mapping_fields.items():
                    found = next((c for c in df.columns if str(c).strip().lower() in aliases), None)
                    col_map[key] = found if found else st.selectbox(f"Select column for {key}", [""] + list(df.columns))

                # Extra columns are kept as-is and will be searchable too
                extra_cols = [c for c in df.columns if c not in col_map.values()]

                if st.button("Add to KB from file"):
                    meta = load_metadata()
                    start_id = int(meta["incident_id"].max()) + 1 if ("incident_id" in meta.columns and not meta.empty) else 1

                    new_rows = []
                    for i, row in df.iterrows():
                        new_entry = {
                            "incident_id": start_id + i,
                            "incident_title": str(row[col_map["incident_title"]]) if col_map["incident_title"] else "",
                            "incident_description": str(row[col_map["incident_description"]]) if col_map["incident_description"] else "",
                            "root_cause": str(row[col_map["root_cause"]]) if col_map["root_cause"] else "",
                            "resolution": str(row[col_map["resolution"]]) if col_map["resolution"] else "",
                            "incident_severity": str(row[col_map["incident_severity"]]) if col_map["incident_severity"] else "",
                            "service_impact": str(row[col_map["service_impact"]]) if col_map["service_impact"] else "",
                            "source_file": uploaded.name,
                            "added_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                        # Keep extra columns as-is
                        for ec in extra_cols:
                            new_entry[str(ec)] = row[ec]
                        new_rows.append(new_entry)

                    if new_rows:
                        meta = pd.concat([meta, pd.DataFrame(new_rows)], ignore_index=True)
                        save_metadata(meta)

                        # Rebuild persisted ALL-COLUMNS index for the new KB shape/content
                        all_fields = get_searchable_columns(meta)
                        texts_all = build_texts_for_fields(meta, all_fields)
                        build_faiss_index_from_texts(embed_model, texts_all)

                        st.success(f"KB updated. Added {len(new_rows)} rows.")

        # Quick Note input
        st.subheader("Quick Note Entry")
        with st.form(key="quick_note_form"):
            q_title = st.text_input("Title", key="qn_title_form")
            q_desc = st.text_area("Description", key="qn_desc_form")
            q_rca = st.text_area("Root Cause", key="qn_rca_form")
            q_res = st.text_area("Resolution", key="qn_res_form")
            q_sev = st.text_input("Severity", key="qn_sev_form")
            q_imp = st.text_area("Impact", key="qn_imp_form")

            submitted = st.form_submit_button("Save Quick Note")

            if submitted:
                if not (q_title.strip() or q_desc.strip() or q_res.strip()):
                    st.warning("Please provide at least one of Title, Description, or Resolution.")
                else:
                    meta = load_metadata()
                    new_id = int(meta["incident_id"].max()) + 1 if ("incident_id" in meta.columns and not meta.empty) else 1

                    desc_to_store = (q_desc.strip() or q_res.strip() or q_title.strip() or "(no description)")

                    new_row = {
                        "incident_id": new_id,
                        "incident_title": q_title.strip(),
                        "incident_description": desc_to_store,
                        "root_cause": q_rca.strip(),
                        "resolution": q_res.strip(),
                        "incident_severity": q_sev.strip(),
                        "service_impact": q_imp.strip(),
                        "source_file": "quick_note",
                        "added_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }

                    meta = pd.concat([meta, pd.DataFrame([new_row])], ignore_index=True)
                    save_metadata(meta)

                    # Rebuild persisted ALL-COLUMNS index
                    all_fields = get_searchable_columns(meta)
                    texts_all = build_texts_for_fields(meta, all_fields)
                    build_faiss_index_from_texts(embed_model, texts_all)

                    st.success(f"Quick Note {new_id} added.")

    # MANAGE KB TAB
    with tab_manage:
        st.header("Manage KB")

        if st.button("Refresh now (Manage KB)", key="refresh_manage_now"):
            do_rerun()

        meta = load_metadata()
        st.write(f"Total incidents: {len(meta)}")
        if not meta.empty:
            st.dataframe(meta, use_container_width=True)
            if is_admin or st.session_state["allow_user_delete"]:
                del_id = st.text_input("Delete by Incident ID")
                if st.button("Delete Incident"):
                    if del_id.strip().isdigit():
                        iid = int(del_id)
                        meta = meta[meta["incident_id"] != iid]
                        save_metadata(meta)

                        # Rebuild persisted ALL-COLUMNS index after delete
                        all_fields = get_searchable_columns(meta)
                        texts_all = build_texts_for_fields(meta, all_fields)
                        build_faiss_index_from_texts(embed_model, texts_all)

                        st.success(f"Incident {iid} deleted.")
                files = meta["source_file"].astype(str).unique().tolist() if "source_file" in meta.columns else []
                del_file = st.selectbox("Delete all from Source File", [""] + files)
                if del_file and st.button("Delete File's Incidents"):
                    meta = meta[meta["source_file"] != del_file]
                    save_metadata(meta)

                    # Rebuild persisted ALL-COLUMNS index after bulk delete
                    all_fields = get_searchable_columns(meta)
                    texts_all = build_texts_for_fields(meta, all_fields)
                    build_faiss_index_from_texts(embed_model, texts_all)

                    st.success(f"All incidents from {del_file} deleted.")
        else:
            st.info("KB empty.")