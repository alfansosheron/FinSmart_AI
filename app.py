"""
app.py - FinSmart AI: An Intelligent Personal Finance Assistant
Smart Expense Tracking with Receipt OCR & ML Categorization.
Built with Streamlit, SQLite, EasyOCR, Scikit-Learn, and Plotly.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, datetime
from PIL import Image, ImageOps

import database
import sample_data
from ml_classifier import classifier, predict_category, is_low_confidence
from ocr_processor import process_receipt_image, CURRENCY_SYMBOLS
from forecaster import forecast_month_end_spending
from financial_coach import build_financial_context, answer_financial_question, format_currency

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="FinSmart AI | Expense Tracker",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Metric Card Styling */
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 5px solid #2563eb;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 12px;
    }
    .metric-title {
        color: #4b5563;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #111827;
        font-size: 1.6rem;
        font-weight: 700;
    }
    /* Section Headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1e293b;
        margin-top: 10px;
        margin-bottom: 15px;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 8px;
    }
    /* Badge */
    .finsmart-badge {
        background-color: #dbeafe;
        color: #1e40af;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 10px;
    }
    /* Minimal Dark Assistant Styling for AI Financial Coach */
    .coach-header-sub {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: -6px;
        margin-bottom: 18px;
    }
    .coach-summary-card {
        background: rgba(30, 41, 59, 0.52);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 22px;
        color: #f1f5f9;
        font-size: 0.96rem;
        line-height: 1.6;
    }
    .coach-summary-tag {
        color: #60a5fa;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 8px;
    }
    .coach-sub-label {
        color: #94a3b8;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 8px 0 10px 0;
    }
    .coach-insight {
        background: rgba(30, 41, 59, 0.36);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-left: 3px solid #3b82f6;
        border-radius: 10px;
        padding: 11px 15px;
        margin-bottom: 10px;
        font-size: 0.9rem;
        color: #e2e8f0;
        line-height: 1.45;
    }
    .coach-insight.warn { border-left-color: #f59e0b; }
    .coach-insight.danger { border-left-color: #ef4444; }
    .coach-insight.ok { border-left-color: #10b981; }
</style>
""", unsafe_allow_html=True)


# Initialize SQLite Database & Seeds on startup
database.init_db()
database.seed_initial_data(sample_data.SEED_EXPENSES)


# ---------------------------------------------------------
# Sidebar Navigation & Project Info
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 💳 **FinSmart AI**")
    st.markdown('<span class="finsmart-badge">Intelligent Personal Finance Assistant</span>', unsafe_allow_html=True)
    st.caption("AI-Assisted Personal Expense Manager")
    
    st.markdown("---")
    page = st.radio(
        "Navigation Menu",
        [
            "📊 Dashboard & Analytics",
            "📈 Month-End Prediction",
            "➕ Add Expense (Manual)",
            "📸 Receipt OCR Scanner",
            "📑 Transaction History",
            "🧠 ML Category Classifier",
            "🤖 AI Financial Coach"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📌 **System Status**")
    st.write("• **Database:** SQLite (Connected)")
    st.write("• **OCR Engine:** EasyOCR (Local CPU)")
    st.write("• **Classifier:** Naive Bayes (Multinomial)")
    
    st.markdown("---")
    st.caption("Team: 4 CSE Students | Tech: Streamlit, SQLite, Scikit-Learn, EasyOCR, Plotly")


# ---------------------------------------------------------
# Page 1: Dashboard & Analytics
# ---------------------------------------------------------
if page == "📊 Dashboard & Analytics":
    # Header with Currency Selector to guarantee strict currency isolation
    avail_currencies = database.get_available_currencies()
    head_col1, head_col2 = st.columns([3, 1])
    with head_col1:
        st.title("📊 Expense Dashboard & Analytics")
        st.markdown("Real-time **all-time** spending overview computed directly from stored SQLite database records.")
    with head_col2:
        selected_currency = st.selectbox(
            "💱 Currency View",
            options=avail_currencies,
            index=0,
            help="Transactions in different currencies are tracked independently and never combined."
        )

    curr_symbol = CURRENCY_SYMBOLS.get(selected_currency, selected_currency)
    stats = database.get_expense_stats(currency=selected_currency)
    df = database.get_all_expenses(currency=selected_currency)

    # KPI Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #2563eb;">
            <div class="metric-title">Total Spending ({selected_currency})</div>
            <div class="metric-value">{curr_symbol}{stats['total_spending']:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #10b981;">
            <div class="metric-title">Transactions ({selected_currency})</div>
            <div class="metric-value">{stats['transaction_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #f59e0b;">
            <div class="metric-title">Average Transaction</div>
            <div class="metric-value">{curr_symbol}{stats['average_expense']:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #ec4899;">
            <div class="metric-title">Top Category</div>
            <div class="metric-value" style="font-size: 1.2rem;">{stats['top_category']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if df.empty:
        st.info(f"No expense transactions recorded in {selected_currency} yet. Use 'Add Expense' or 'Receipt OCR Scanner' to get started!")
    else:
        # Visual Charts Row
        chart_col1, chart_col2 = st.columns([1, 1])

        with chart_col1:
            st.markdown(f'<div class="section-header">🍩 Category Spending Breakdown ({selected_currency})</div>', unsafe_allow_html=True)
            cat_df = df.groupby("category")["amount"].sum().reset_index()
            fig_pie = px.pie(
                cat_df,
                names="category",
                values="amount",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                legend=dict(orientation="h", y=-0.1)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with chart_col2:
            st.markdown(f'<div class="section-header">📈 Spending Over Time (Daily - {selected_currency})</div>', unsafe_allow_html=True)
            df_sorted = df.sort_values("expense_date")
            time_df = df_sorted.groupby("expense_date")["amount"].sum().reset_index()
            fig_bar = px.bar(
                time_df,
                x="expense_date",
                y="amount",
                labels={"expense_date": "Date", "amount": f"Total Amount ({curr_symbol})"},
                color="amount",
                color_continuous_scale="Blues"
            )
            fig_bar.update_layout(
                margin=dict(t=10, b=10, l=10, r=10),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Recent Transactions Table
        st.markdown(f'<div class="section-header">🕒 Recent Transactions ({selected_currency})</div>', unsafe_allow_html=True)
        display_df = df[["id", "expense_date", "amount", "currency", "category", "description", "source"]].head(8).copy()
        display_df["amount"] = display_df["amount"].apply(lambda x: f"{curr_symbol}{x:,.2f}")
        display_df = display_df.rename(columns={
            "id": "ID",
            "expense_date": "Date",
            "amount": f"Amount ({curr_symbol})",
            "currency": "Currency",
            "category": "Category",
            "description": "Description",
            "source": "Source"
        })
        st.dataframe(display_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# Page 2: Manual Expense Entry
# ---------------------------------------------------------
elif page == "➕ Add Expense (Manual)":
    st.title("➕ Add Expense Manually")
    st.markdown("Record a new transaction directly. Enter a description and FinSmart AI's Naive Bayes model will suggest the appropriate category in real time.")

    col1, col2 = st.columns(2)
    with col1:
        expense_date = st.date_input("Date of Expense", value=date.today(), key="manual_expense_date")
        curr_col, amt_col = st.columns([1, 2])
        with curr_col:
            manual_curr = st.selectbox(
                "Currency",
                options=["INR", "USD", "EUR", "GBP"],
                index=0,
                key="manual_expense_curr"
            )
        manual_sym = CURRENCY_SYMBOLS.get(manual_curr, manual_curr)
        with amt_col:
            amount = st.number_input(
                f"Amount ({manual_sym})",
                min_value=0.01,
                max_value=500000.0,
                value=150.0,
                step=10.0,
                key="manual_expense_amount"
            )

    with col2:
        description = st.text_input(
            "Expense Description", 
            placeholder="e.g. Uber ride to college, Biryani lunch, Pharmacy medicines",
            key="manual_expense_desc"
        )
        
        # Real-time ML Prediction from description
        suggested_cat = "Food & Dining"
        confidence = 0.0
        desc_clean = description.strip() if description else ""
        if desc_clean:
            suggested_cat, confidence, _ = predict_category(desc_clean)
        else:
            st.session_state["_manual_cat_override"] = False

        # Pre-select recommended category without overwriting an explicit manual choice
        if (
            desc_clean
            and not st.session_state.get("_manual_cat_override", False)
            and st.session_state.get("_manual_last_desc") != desc_clean
        ):
            st.session_state["manual_cat_select"] = (
                suggested_cat if suggested_cat in sample_data.EXPENSE_CATEGORIES else sample_data.EXPENSE_CATEGORIES[0]
            )
            st.session_state["_manual_last_desc"] = desc_clean
        elif "manual_cat_select" not in st.session_state:
            st.session_state["manual_cat_select"] = (
                suggested_cat if suggested_cat in sample_data.EXPENSE_CATEGORIES else sample_data.EXPENSE_CATEGORIES[0]
            )

        category = st.selectbox(
            "Category (AI Recommended)",
            options=sample_data.EXPENSE_CATEGORIES,
            key="manual_cat_select",
            on_change=lambda: st.session_state.__setitem__("_manual_cat_override", True),
        )

    if description and description.strip():
        if is_low_confidence(confidence, description):
            st.warning(
                f"⚠️ **Low AI Confidence:** Tentative suggestion `{suggested_cat}` "
                f"(Confidence: **{confidence * 100:.1f}%**) — please verify or choose the category manually."
            )
        else:
            st.info(f"🤖 **Live AI Recommendation:** `{suggested_cat}` (Confidence: **{confidence * 100:.1f}%**)")

    if st.button("💾 Save Expense to Database", type="primary", use_container_width=True):
        if not description or not description.strip():
            st.error("Please enter a description for the expense.")
        elif amount <= 0:
            st.error(f"Please enter a valid amount greater than {manual_sym}0.")
        else:
            try:
                new_id = database.add_expense(
                    expense_date=str(expense_date),
                    amount=amount,
                    category=category,
                    description=description,
                    source="manual",
                    currency=manual_curr
                )
                st.session_state["_manual_cat_override"] = False
                st.success(f"✅ Expense successfully saved with ID #{new_id} ({manual_curr} {manual_sym}{amount:,.2f})!")
                st.balloons()
            except Exception as exc:
                st.error(f"❌ Could not save expense: {exc}")


# ---------------------------------------------------------
# Page 3: Receipt OCR Scanner
# ---------------------------------------------------------
elif page == "📸 Receipt OCR Scanner":
    st.title("📸 Receipt Image OCR Scanner")
    st.markdown("Upload a photo or scanned copy of a receipt. Real text extraction is performed via **EasyOCR**, followed by automated field parsing. **All extracted fields remain fully editable before saving.**")

    # Informational Alert
    st.info("💡 **For Demonstration:** You can upload any receipt image, or use the pre-generated `sample_receipt.png` provided in the project folder.")

    uploaded_file = st.file_uploader(
        "Upload Receipt Image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        try:
            raw_image = Image.open(uploaded_file)
            display_image = ImageOps.exif_transpose(raw_image)
        except Exception as exc:
            st.error(f"❌ Unable to open uploaded image: {exc}")
            st.stop()

        # Cache OCR result by unique file signature to avoid expensive CPU re-runs
        file_signature = f"{uploaded_file.name}_{uploaded_file.size}"
        if (
            "ocr_cache_sig" not in st.session_state 
            or st.session_state.ocr_cache_sig != file_signature
            or "line_items" not in st.session_state.get("ocr_result", {})
            or "currency" not in st.session_state.get("ocr_result", {})
            or "amount_detected" not in st.session_state.get("ocr_result", {})
            or "fields_needing_review" not in st.session_state.get("ocr_result", {})
        ):
            try:
                with st.spinner("🔍 Running EasyOCR text extraction and regex parser..."):
                    st.session_state.ocr_result = process_receipt_image(raw_image)
                    st.session_state.ocr_cache_sig = file_signature
            except Exception as exc:
                st.error(f"❌ OCR processing failed for this image: {exc}")
                st.stop()

        ocr_result = st.session_state.ocr_result

        col_img, col_proc = st.columns([1, 1])
        with col_img:
            st.image(display_image, caption="Uploaded Receipt Image", use_container_width=True)

        with col_proc:
            ocr_conf_pct = ocr_result.get("ocr_confidence", 0.0) * 100
            proc_time = ocr_result.get("processing_time_sec", 0.0)
            if not ocr_result.get("lines"):
                st.error("❌ No readable text was detected in this image. Please try a clearer photo or enter fields manually.")
            else:
                st.success("✅ Real OCR extraction complete!")
            st.caption(
                f"Lines identified: **{len(ocr_result['lines'])}** | "
                f"OCR Text Confidence: **{ocr_conf_pct:.1f}%** | "
                f"Time: **{proc_time:.2f}s**"
            )
            conf_pct = ocr_result['category_confidence'] * 100
            ocr_text_for_check = (
                f"{ocr_result.get('description', '')} "
                f"{' '.join(it['item'] for it in ocr_result.get('line_items', [])[:4])}".strip()
                or ocr_result.get('raw_text', '')
            )
            if is_low_confidence(ocr_result['category_confidence'], ocr_text_for_check):
                st.warning(
                    f"⚠️ Low category confidence: **{ocr_result['suggested_category']}** "
                    f"({conf_pct:.1f}%) — please review the category manually below."
                )
            else:
                st.caption(f"Suggested Category: **{ocr_result['suggested_category']}** ({conf_pct:.1f}% confidence)")
            st.caption(f"Detected Currency: **{ocr_result.get('currency', 'INR')}** ({ocr_result.get('currency_symbol', '₹')})")

            review_fields = ocr_result.get("fields_needing_review", [])
            if review_fields:
                st.warning(f"📝 **Fields Needing Manual Verification:** {', '.join(review_fields)}")

        st.markdown('<div class="section-header">✏️ Review & Edit Extracted Details Before Saving</div>', unsafe_allow_html=True)
        st.markdown("Confirm or modify the extracted values below prior to writing to the database:")

        # Clear warnings for unconfirmed/ambiguous fields
        if not ocr_result.get("amount_detected", True) or float(ocr_result.get("amount", 0.0)) <= 0:
            st.warning("⚠️ **Notice:** No reliable total amount was detected on this receipt. Please enter the correct total manually before saving.")

        if not ocr_result.get("merchant_detected", True):
            st.warning("⚠️ **Notice:** Merchant / store name could not be confirmed automatically. Please review the description field below.")

        if not ocr_result.get("currency_detected", True):
            st.warning("⚠️ **Notice:** Currency was not clearly identified or appears ambiguous on this receipt. Please verify and confirm the currency before saving.")

        if not ocr_result.get("date_detected", True):
            st.warning("⚠️ **Notice:** No date was detected on this receipt image. Please select and confirm the date manually below.")
        elif ocr_result.get("date_uncertain", False):
            st.info("ℹ️ **Date Format Check:** Numeric day/month values may be ambiguous (DD/MM vs MM/DD). Please verify the extracted date below.")

        if ocr_result.get("ocr_confidence", 1.0) < 0.45:
            st.warning("⚠️ **Low Image Readability:** OCR text confidence is low. Please verify all extracted values before saving.")

        with st.form("ocr_edit_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                # Currency and Amount fields (editable)
                curr_options = ["INR", "USD", "EUR", "GBP"]
                detected_curr = ocr_result.get("currency", "INR")
                default_curr_idx = curr_options.index(detected_curr) if detected_curr in curr_options else 0

                c_col1, c_col2 = st.columns([1, 2])
                with c_col1:
                    edit_currency = st.selectbox(
                        "Currency",
                        options=curr_options,
                        index=default_curr_idx,
                        key=f"ocr_edit_currency_{file_signature}"
                    )
                edit_symbol = CURRENCY_SYMBOLS.get(edit_currency, edit_currency)

                with c_col2:
                    parsed_amt_val = float(ocr_result.get("amount", 0.0))
                    amt_label = (
                        f"Extracted Amount ({edit_symbol})"
                        if ocr_result.get("amount_detected", True) and parsed_amt_val > 0
                        else f"Total Amount ({edit_symbol}) — Manual Entry Required"
                    )
                    edit_amount = st.number_input(
                        amt_label,
                        min_value=0.0,
                        max_value=500000.0,
                        value=parsed_amt_val if parsed_amt_val > 0 else 0.0,
                        step=5.0,
                        key=f"ocr_edit_amount_{file_signature}"
                    )
                # Date field (editable) - handles missing date gracefully
                date_label = "Extracted Date" if ocr_result.get("date_detected", False) else "Expense Date (Manual Entry Required — No Date Found)"
                try:
                    if ocr_result.get("date"):
                        default_date = datetime.strptime(ocr_result["date"], "%Y-%m-%d").date()
                    else:
                        default_date = date.today()
                except Exception:
                    default_date = date.today()
                edit_date = st.date_input(date_label, value=default_date, key=f"ocr_edit_date_{file_signature}")

            with col2:
                # Description field (editable)
                edit_desc = st.text_input(
                    "Extracted Description / Merchant",
                    value=ocr_result["description"],
                    key=f"ocr_edit_desc_{file_signature}"
                )
                # Category suggestion (editable dropdown)
                suggested = ocr_result["suggested_category"]
                cat_idx = sample_data.EXPENSE_CATEGORIES.index(suggested) if suggested in sample_data.EXPENSE_CATEGORIES else 0
                edit_category = st.selectbox(
                    f"Category (AI Recommendation: {suggested})",
                    options=sample_data.EXPENSE_CATEGORIES,
                    index=cat_idx,
                    key=f"ocr_edit_category_{file_signature}"
                )

            # Extracted Line Items Section - Placed IMMEDIATELY below the editable receipt fields
            line_items = ocr_result.get("line_items", [])
            with st.expander(f"🛒 Extracted Line Items ({len(line_items)} items detected)", expanded=True):
                if line_items:
                    items_df = pd.DataFrame(line_items)
                    items_df["Formatted Price"] = items_df["price"].apply(lambda p: f"{edit_symbol}{p:,.2f}")
                    items_df = items_df.rename(columns={"item": "Item Description", "Formatted Price": f"Price ({edit_symbol})"})
                    st.dataframe(
                        items_df[["Item Description", f"Price ({edit_symbol})"]],
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("ℹ️ No individual itemized lines were detected on this receipt. You can inspect all detected lines in the Raw OCR section below.")

            allow_duplicate_ocr = st.checkbox(
                "Allow saving if a matching receipt transaction already exists",
                value=False,
                key="ocr_allow_duplicate",
            )
            save_ocr_btn = st.form_submit_button("💾 Confirm & Save Extracted Expense to Database", use_container_width=True)

            if save_ocr_btn:
                if edit_amount <= 0:
                    st.error("Please enter a valid expense amount greater than 0 before saving.")
                elif not edit_desc or not edit_desc.strip():
                    st.error("Please enter a valid merchant name or expense description before saving.")
                else:
                    desc_clean = edit_desc.strip()
                    txn_sig = (str(edit_date), round(float(edit_amount), 2), edit_currency, desc_clean.lower())
                    saved_sigs = st.session_state.setdefault("saved_ocr_txns", set())

                    db_duplicate = False
                    if not allow_duplicate_ocr:
                        if txn_sig in saved_sigs:
                            db_duplicate = True
                        else:
                            existing_df = database.get_all_expenses(currency=edit_currency)
                            if not existing_df.empty:
                                dup_mask = (
                                    (existing_df["expense_date"].astype(str) == str(edit_date))
                                    & ((existing_df["amount"].astype(float) - float(edit_amount)).abs() < 0.01)
                                    & (existing_df["description"].astype(str).str.strip().str.lower() == desc_clean.lower())
                                    & (existing_df["source"].astype(str) == "ocr")
                                )
                                db_duplicate = bool(dup_mask.any())

                    if db_duplicate and not allow_duplicate_ocr:
                        st.warning("⚠️ A matching receipt transaction has already been saved. Enable the checkbox above if you intend to save a duplicate.")
                    else:
                        try:
                            new_id = database.add_expense(
                                expense_date=str(edit_date),
                                amount=edit_amount,
                                category=edit_category,
                                description=desc_clean,
                                source="ocr",
                                currency=edit_currency
                            )
                            saved_sigs.add(txn_sig)
                            st.success(f"✅ Successfully saved OCR receipt expense with ID #{new_id} ({edit_currency} {edit_symbol}{edit_amount:,.2f})!")
                            st.balloons()
                        except Exception as exc:
                            st.error(f"❌ Could not save extracted expense: {exc}")

        # Raw OCR Text Viewer Accordion for academic transparency
        with st.expander("🔍 Inspect Authentic Raw OCR Text Lines"):
            st.markdown("**All text extracted by EasyOCR:**")
            st.text_area("Raw Text Output", value=ocr_result["raw_text"], height=160, disabled=True)
            st.markdown("**Individual Detected Lines:**")
            st.json(ocr_result["lines"])


# ---------------------------------------------------------
# Page 4: Transaction History
# ---------------------------------------------------------
elif page == "📑 Transaction History":
    st.title("📑 Transaction History & Management")
    st.markdown("Search, filter, inspect, and delete stored expenses in the SQLite database.")

    df = database.get_all_expenses()

    if df.empty:
        st.info("No transactions found in the database.")
    else:
        # Filter controls
        f_col1, f_col2, f_col3, f_col4 = st.columns([1, 1, 1, 1])
        with f_col1:
            category_filter = st.multiselect(
                "Filter by Category",
                options=sample_data.EXPENSE_CATEGORIES,
                default=[]
            )
        with f_col2:
            currency_filter = st.multiselect(
                "Filter by Currency",
                options=database.get_available_currencies(),
                default=[]
            )
        with f_col3:
            source_filter = st.multiselect(
                "Filter by Source",
                options=["manual", "ocr"],
                default=[]
            )
        with f_col4:
            search_query = st.text_input("Search Description", placeholder="e.g. Swiggy, Uber, PVR")

        # Apply filters
        filtered_df = df.copy()
        if category_filter:
            filtered_df = filtered_df[filtered_df["category"].isin(category_filter)]
        if currency_filter:
            filtered_df = filtered_df[filtered_df["currency"].isin(currency_filter)]
        if source_filter:
            filtered_df = filtered_df[filtered_df["source"].isin(source_filter)]
        if search_query.strip():
            filtered_df = filtered_df[
                filtered_df["description"].astype(str).str.contains(search_query.strip(), case=False, na=False, regex=False)
            ]

        if not filtered_df.empty:
            curr_sums = (
                filtered_df.groupby("currency")["amount"]
                .agg(["count", "sum"])
                .reset_index()
            )
            totals_text = " | ".join(
                f"{row['currency']}: {CURRENCY_SYMBOLS.get(row['currency'], row['currency'])}{row['sum']:,.2f} ({int(row['count'])})"
                for _, row in curr_sums.iterrows()
            )
            st.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** total transactions • Totals (isolated by currency): **{totals_text}**")
        else:
            st.caption(f"Showing **0** of **{len(df)}** total transactions matching filters.")

        # Display table
        table_view = filtered_df[["id", "expense_date", "amount", "currency", "category", "description", "source", "created_at"]].copy()
        table_view["amount_formatted"] = table_view.apply(
            lambda r: f"{CURRENCY_SYMBOLS.get(r['currency'], r['currency'])}{r['amount']:,.2f}",
            axis=1
        )
        st.dataframe(
            table_view[["id", "expense_date", "amount_formatted", "currency", "category", "description", "source"]],
            column_config={
                "id": "ID",
                "expense_date": "Date",
                "amount_formatted": "Amount",
                "currency": "Currency",
                "category": "Category",
                "description": "Description",
                "source": "Source"
            },
            use_container_width=True,
            hide_index=True
        )

        # CSV Download & Delete Actions
        act_col1, act_col2 = st.columns([1, 1])
        with act_col1:
            csv = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Filtered Transactions to CSV",
                data=csv,
                file_name="finsmart_expenses.csv",
                mime="text/csv",
                use_container_width=True
            )

        with act_col2:
            with st.expander("🗑️ Delete a Transaction"):
                del_id = st.number_input("Enter Transaction ID to delete", min_value=1, step=1)
                if st.button("Delete Transaction", type="secondary"):
                    try:
                        if database.delete_expense(int(del_id)):
                            st.success(f"Transaction #{int(del_id)} deleted successfully.")
                            st.rerun()
                        else:
                            st.error(f"Transaction #{int(del_id)} not found.")
                    except Exception as exc:
                        st.error(f"Could not delete transaction: {exc}")


# ---------------------------------------------------------
# Page 5: ML Category Classifier (Naive Bayes Inspector)
# ---------------------------------------------------------
elif page == "🧠 ML Category Classifier":
    st.title("🧠 Naive Bayes Expense Classifier")
    st.markdown("Transparent prototype demonstration of **Multinomial Naive Bayes (MNB)** for automated expense categorization. Designed for VTU CSE evaluation.")

    metrics = classifier.get_metrics()

    # Model Overview Metrics
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("Model Architecture", "TF-IDF + MultinomialNB")
    with m_col2:
        st.metric("Validation Accuracy", f"{metrics['accuracy']*100:.1f}%")
    with m_col3:
        st.metric("Training Samples", f"{metrics['total_samples']} samples ({metrics['classes_count']} categories)")

    st.markdown('<div class="section-header">🧪 Live Interactive Category Predictor</div>', unsafe_allow_html=True)
    st.markdown("Enter any realistic expense text to inspect real-time Naive Bayes class probabilities:")

    user_text = st.text_input(
        "Enter Expense Description",
        value="Auto rickshaw ride to railway station"
    )

    if user_text.strip():
        pred_cat, conf, all_probs = predict_category(user_text)
        low_conf = is_low_confidence(conf, user_text)

        res_col1, res_col2 = st.columns([1, 1])
        with res_col1:
            if low_conf:
                st.warning("⚠️ Low prediction confidence — please select the category manually.")
                st.markdown(f"### Tentative Guess: **`{pred_cat}`**")
            else:
                st.markdown(f"### Predicted: **`{pred_cat}`**")
            st.progress(conf)
            st.write(f"Confidence Score: **{conf*100:.2f}%**")
            st.caption("Multinomial Naive Bayes computes posterior probability $P(Category | Words)$ using Bayes' Theorem with Laplace smoothing (α=0.5).")

        with res_col2:
            # Probability distribution bar chart
            prob_df = pd.DataFrame(list(all_probs.items()), columns=["Category", "Probability"])
            prob_df["Percentage"] = prob_df["Probability"] * 100
            prob_df = prob_df.sort_values("Percentage", ascending=True)

            fig_probs = px.bar(
                prob_df,
                x="Percentage",
                y="Category",
                orientation="h",
                labels={"Percentage": "Probability (%)", "Category": ""},
                color="Percentage",
                color_continuous_scale="Viridis"
            )
            fig_probs.update_layout(
                margin=dict(t=5, b=5, l=5, r=5),
                coloraxis_showscale=False,
                height=280
            )
            st.plotly_chart(fig_probs, use_container_width=True)

    # Educational notes for VTU CSE Presentation
    with st.expander("📚 VTU CSE Viva Notes: Why Naive Bayes for Expense Classification?"):
        st.markdown("""
        1. **Text Vectorization:** Descriptions are tokenized using `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) with unigrams and bigrams to capture merchant context (e.g., 'fuel bunk', 'movie tickets').
        2. **Bayes' Theorem Formulation:**
           $$P(C_k | x) \\propto P(C_k) \\prod_{i=1}^{n} P(x_i | C_k)$$
           where $C_k$ is the expense category and $x_i$ represents extracted word features.
        3. **Laplace Smoothing ($\alpha=0.5$):** Prevents zero-probability issues when encountering words not present in the training set.
        4. **Computational Efficiency:** Naive Bayes is extremely fast, operates with zero network overhead, and requires minimal RAM, making it ideal for edge and offline expense categorization prototypes.
        """)

# ---------------------------------------------------------
# Page: Month-End Spending Prediction (Prophet)
# ---------------------------------------------------------
elif page == "📈 Month-End Prediction":
    avail_currencies = database.get_available_currencies()
    head_col1, head_col2 = st.columns([3, 1])
    with head_col1:
        st.title("📈 Month-End Spending Prediction")
        st.markdown("Forecasts remaining expenditure through the end of the current month using **Prophet** on a single currency at a time.")
    with head_col2:
        forecast_curr = st.selectbox(
            "💱 Forecast Currency",
            options=avail_currencies,
            index=0,
            key="forecast_currency_select",
            help="Forecasts are computed strictly for one currency at a time."
        )

    curr_sym = CURRENCY_SYMBOLS.get(forecast_curr, forecast_curr)
    try:
        result = forecast_month_end_spending(currency=forecast_curr)
    except Exception as exc:
        st.error(f"❌ Unable to compute Prophet forecast right now: {exc}")
        st.stop()

    if result["status"] != "ok":
        st.warning(f"⚠️ **Forecast Unavailable:** {result['message']}")
        st.info(
            f"**Actual Spend So Far ({result['month_start']} to {result['as_of_date']}):** "
            f"{curr_sym}{result['actual_to_date']:,.2f} ({forecast_curr})"
        )
    else:
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #2563eb;">
                <div class="metric-title">Current Month MTD ({result['month_start']} – {result['as_of_date']})</div>
                <div class="metric-value">{curr_sym}{result['actual_to_date']:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        with m_col2:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #f59e0b;">
                <div class="metric-title">Predicted Remaining ({forecast_curr})</div>
                <div class="metric-value">{curr_sym}{result['predicted_remaining']:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        with m_col3:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #10b981;">
                <div class="metric-title">Estimated Month-End Total</div>
                <div class="metric-value">{curr_sym}{result['estimated_month_end']:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            f"Forecast window: **{result['month_start']}** to **{result['month_end']}** (as of {result['as_of_date']}) | "
            f"80% Uncertainty Range: **{curr_sym}{result['estimated_month_end_low']:,.2f}** – "
            f"**{curr_sym}{result['estimated_month_end_high']:,.2f}** ({forecast_curr}) | "
            f"Model: **{result.get('model_used', 'Prophet')}**"
        )

        # Data coverage & statistical reliability explanation
        ds_info = result.get("data_summary", {})
        rel_level = result.get("reliability_level", "moderate")
        reasons = result.get("reliability_reasons", [])
        coverage_summary = (
            f"**Historical Data:** {ds_info.get('active_days', 0)} active spending day(s) and "
            f"{ds_info.get('zero_days', 0)} zero-spend day(s) across {ds_info.get('span_days', 0)} calendar day(s) "
            f"({ds_info.get('current_month_active_days', 0)} active day(s) in current month)."
        )
        if reasons:
            reason_text = " ".join(reasons)
        else:
            reason_text = "Consistent daily history supports a steady short-term trend."

        if rel_level == "high":
            st.success(f"✅ **Forecast Reliability: High** — {coverage_summary} {reason_text}")
        elif rel_level == "moderate":
            st.info(f"ℹ️ **Forecast Reliability: Moderate** — {coverage_summary} {reason_text}")
        else:
            st.warning(f"⚠️ **Forecast Reliability: Low (Statistical Estimate Only)** — {coverage_summary} {reason_text}")

        # Compare adjusted vs unadjusted forecast when exceptional one-time expenses were isolated
        outliers = result.get("outliers", [])
        unadj = result.get("unadjusted_comparison")
        if outliers and unadj:
            outlier_desc = ", ".join(
                f"{curr_sym}{o['amount']:,.2f} ({o['description']} on {o['date']})"
                for o in outliers[:3]
            )
            st.info(
                f"🔍 **Exceptional One-Time Expense(s) Isolated:** {outlier_desc}. "
                f"Without isolating these one-time spikes, raw Prophet would extrapolate **{curr_sym}{unadj['estimated_month_end']:,.2f}** "
                f"(+{curr_sym}{unadj['predicted_remaining']:,.2f} remaining). "
                f"Everyday-trend Prophet estimate: **{curr_sym}{result['estimated_month_end']:,.2f}** "
                f"(Simple daily-pace baseline: {curr_sym}{result.get('baseline_month_end', 0.0):,.2f})."
            )
        elif result.get("baseline_month_end") is not None:
            st.caption(
                f"Simple daily-average baseline comparison: **{curr_sym}{result['baseline_month_end']:,.2f}** ({forecast_curr})"
            )

        fc_df = result["forecast_df"]
        fig_fc = go.Figure()

        fig_fc.add_trace(go.Scatter(
            x=pd.concat([fc_df["ds"], fc_df["ds"][::-1]]),
            y=pd.concat([fc_df["yhat_upper"], fc_df["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Uncertainty Interval"
        ))

        fig_fc.add_trace(go.Scatter(
            x=fc_df["ds"],
            y=fc_df["yhat"],
            mode="lines",
            line=dict(color="#2563eb", width=2, dash="dash"),
            name="Predicted Daily Spend"
        ))

        actual_points = fc_df.dropna(subset=["y_actual"])
        fig_fc.add_trace(go.Scatter(
            x=actual_points["ds"],
            y=actual_points["y_actual"],
            mode="markers+lines",
            marker=dict(color="#10b981", size=7),
            line=dict(color="#10b981", width=2),
            name=f"Actual Daily Spend ({forecast_curr})"
        ))

        fig_fc.update_layout(
            title=f"Actual vs. Prophet Forecast ({forecast_curr})",
            xaxis_title="Date",
            yaxis_title=f"Daily Amount ({curr_sym})",
            margin=dict(t=40, b=10, l=10, r=10),
            legend=dict(orientation="h", y=-0.18)
        )
        st.plotly_chart(fig_fc, use_container_width=True)


# ---------------------------------------------------------
# Page 7: AI Financial Coach (Assistant-First Experience)
# ---------------------------------------------------------
elif page == "🤖 AI Financial Coach":
    import html as _html

    def _get_assistant_reply(question_text: str, currency_code: str, context_data: dict) -> str:
        """Delegate conversational queries to the grounded offline Coach backend."""
        return answer_financial_question(question_text, currency=currency_code, context=context_data)["answer"]

    # Gather currencies from expenses and existing optional budgets (strict isolation)
    expense_currencies = database.get_available_currencies()
    all_budgets_df = database.get_budgets(currency=None)
    budget_currencies = (
        sorted(set(all_budgets_df["currency"].str.upper().tolist()))
        if not all_budgets_df.empty else []
    )
    coach_currencies = list(expense_currencies)
    for bc in budget_currencies:
        if bc not in coach_currencies:
            coach_currencies.append(bc)

    # ---------------------------------------------------------
    # 1. WELCOME SECTION & AI FINANCIAL SUMMARY
    # ---------------------------------------------------------
    head_col1, head_col2 = st.columns([4, 1])
    with head_col1:
        st.title("🤖 AI Financial Coach")
    with head_col2:
        coach_curr = st.selectbox(
            "Currency",
            options=coach_currencies,
            index=0,
            key="coach_currency_select",
            label_visibility="collapsed",
            help="Analysis and chat are strictly isolated per currency."
        )

    st.markdown(
        '<div class="coach-header-sub">Welcome to your <strong>FinSmart AI</strong> personal assistant — '
        'clear spending insights and answers grounded in your actual records.</div>',
        unsafe_allow_html=True,
    )

    ctx = build_financial_context(currency=coach_curr)
    sa = ctx["spending_analysis"]
    fc = ctx["forecast"]
    be = ctx["budget_evaluation"]
    recs = ctx["recommendations"]
    outlier = sa.get("outlier_info", {})

    # Short automatically generated AI summary (data-accurate)
    if not sa["has_any_data"]:
        summary_text = (
            f"You haven't recorded any {coach_curr} transactions yet. Once you add an expense or scan a receipt, "
            f"I'll summarize your spending, highlight patterns, and forecast your month-end total."
        )
    elif sa["current_month_total"] == 0:
        summary_parts = [
            f"No {coach_curr} transactions are recorded for {sa['month_label']} yet ({format_currency(0.0, coach_curr)})."
        ]
        if sa["prev_month_total"] > 0 and sa["all_time_highest_category"]:
            hist_top = sa["all_time_highest_category"]
            summary_parts.append(
                f"Completed {sa['prev_month_label']} totaled {format_currency(sa['prev_month_total'], coach_curr)}, "
                f"led by {hist_top['category']} ({hist_top['percentage']:.0f}%)."
            )
        elif sa["all_time_total"] > 0:
            summary_parts.append(
                f"Earlier {coach_curr} history totals {format_currency(sa['all_time_total'], coach_curr)}."
            )
        if be.get("prev_month_exceeded"):
            p_ex = be["prev_month_exceeded"][0]
            summary_parts.append(
                f"That exceeded your {p_ex['category']} budget ({format_currency(p_ex['monthly_limit'], coach_curr)}) "
                f"by {format_currency(p_ex['prev_over_by'], coach_curr)}."
            )
        elif be.get("has_budgets"):
            summary_parts.append(f"Your {coach_curr} budget(s) stand at 0% so far this month.")
        summary_text = " ".join(summary_parts)
    else:
        top_cat = sa["highest_category"]
        if outlier.get("has_large_outlier"):
            out = outlier["outlier"]
            summary_parts = [
                f"In {sa['month_label']} (month-to-date), you've spent {format_currency(sa['current_month_total'], coach_curr)} "
                f"across {sa['current_month_count']} transactions — {format_currency(out['amount'], coach_curr)} of that is a "
                f"one-time {out['category']} expense, while everyday spend is {format_currency(outlier['regular_total'], coach_curr)}."
            ]
        else:
            summary_parts = [
                f"In {sa['month_label']} (month-to-date), you've spent {format_currency(sa['current_month_total'], coach_curr)} "
                f"across {sa['current_month_count']} transaction(s), led by {top_cat['category']} ({top_cat['percentage']:.0f}%)."
            ]
        if sa["prev_month_total"] > 0 and sa["month_change_pct"] is not None:
            direction = "higher" if sa["month_change_amount"] >= 0 else "lower"
            summary_parts.append(
                f"Total MTD is {abs(sa['month_change_pct']):.0f}% {direction} than completed {sa['prev_month_label']} "
                f"({format_currency(sa['prev_month_total'], coach_curr)})."
            )
        if fc.get("status") == "ok" and fc.get("estimated_month_end") is not None:
            if fc.get("is_skewed"):
                summary_parts.append(
                    f"Prophet's trend estimate ({format_currency(fc['estimated_month_end'], coach_curr)}) is skewed upward by the single-day spike and should not be treated as guaranteed."
                )
            else:
                summary_parts.append(
                    f"Prophet estimates roughly {format_currency(fc['estimated_month_end'], coach_curr)} by month-end (not guaranteed)."
                )
        if be.get("exceeded_100"):
            summary_parts.append(f"Alert: {len(be['exceeded_100'])} budget(s) exceeded.")
        elif be.get("warnings_80"):
            summary_parts.append(f"Heads up: {len(be['warnings_80'])} budget(s) reached 80%+.")
        summary_text = " ".join(summary_parts)

    st.markdown(
        f'<div class="coach-summary-card">'
        f'<div class="coach-summary-tag">FinSmart AI Summary • {_html.escape(coach_curr)} • {_html.escape(sa["month_label"])}</div>'
        f'<div>{_html.escape(summary_text)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # 2. INTELLIGENT FINANCIAL INSIGHTS (Max 3 Concise Insights)
    # ---------------------------------------------------------
    insights = []
    if sa["has_any_data"]:
        # 1) Optional budget alerts (current month, or completed-month context when current month empty)
        if be.get("exceeded_100"):
            b = be["exceeded_100"][0]
            insights.append((
                "danger",
                f"{b['category']} has exceeded its {format_currency(b['monthly_limit'], coach_curr)} budget ({b['utilization_pct']:.0f}% used)."
            ))
        elif be.get("warnings_80"):
            b = be["warnings_80"][0]
            insights.append((
                "warn",
                f"{b['category']} has reached {b['utilization_pct']:.0f}% of its {format_currency(b['monthly_limit'], coach_curr)} monthly budget."
            ))
        elif sa["current_month_count"] == 0 and be.get("prev_month_exceeded"):
            p_ex = be["prev_month_exceeded"][0]
            insights.append((
                "warn",
                f"Completed {sa['prev_month_label']} ({format_currency(p_ex['prev_spent'], coach_curr)}) exceeded your {p_ex['category']} budget ({format_currency(p_ex['monthly_limit'], coach_curr)})."
            ))

        # 2) Highest spending category / outlier vs everyday insight
        if sa["highest_category"]:
            hc = sa["highest_category"]
            if outlier.get("has_large_outlier") and outlier.get("regular_breakdown"):
                reg_top = outlier["regular_breakdown"][0]
                insights.append((
                    "info",
                    f"Top driver: {hc['category']} ({format_currency(hc['amount'], coach_curr)}, {hc['percentage']:.0f}%); everyday spend ({format_currency(outlier['regular_total'], coach_curr)}) is led by {reg_top['category']} ({format_currency(reg_top['amount'], coach_curr)})."
                ))
            else:
                insights.append((
                    "info",
                    f"Top {sa['month_label']} category: {hc['category']} at {format_currency(hc['amount'], coach_curr)} ({hc['percentage']:.0f}% of monthly spend)."
                ))
        elif sa["all_time_highest_category"]:
            hc = sa["all_time_highest_category"]
            insights.append((
                "info",
                f"Historical top driver (prior months): {hc['category']} accounts for {hc['percentage']:.0f}% ({format_currency(hc['amount'], coach_curr)}) of recorded spend."
            ))

        # 3) Prophet forecast (calibrated with caveat if skewed) or saving opportunity
        if fc.get("status") == "ok" and fc.get("estimated_month_end") is not None and not fc.get("is_skewed"):
            insights.append((
                "info",
                f"Month-end outlook: Prophet estimates ~{format_currency(fc['estimated_month_end'], coach_curr)} through {fc['month_end']} (statistical estimate, not guaranteed)."
            ))
        elif recs:
            clean_rec = recs[0].replace("**", "")
            insights.append(("ok", clean_rec))

        if len(insights) < 3 and len(recs) > 1:
            clean_rec2 = recs[1].replace("**", "")
            if not any(clean_rec2 == x[1] for x in insights):
                insights.append(("ok", clean_rec2))

    if insights:
        st.markdown('<div class="coach-sub-label">Key Insights</div>', unsafe_allow_html=True)
        for tone, text in insights[:3]:
            cls_name = f"coach-insight {tone}" if tone in ("warn", "danger", "ok") else "coach-insight"
            st.markdown(
                f'<div class="{cls_name}">{_html.escape(text)}</div>',
                unsafe_allow_html=True,
            )

    # ---------------------------------------------------------
    # 3. CONVERSATIONAL AI INTERFACE (Primary Focus)
    # ---------------------------------------------------------
    chat_top1, chat_top2 = st.columns([5, 1])
    with chat_top1:
        st.markdown('<div class="coach-sub-label" style="margin-top: 18px;">Conversation</div>', unsafe_allow_html=True)

    if "coach_chat_history" not in st.session_state:
        st.session_state.coach_chat_history = {}

    if coach_curr not in st.session_state.coach_chat_history:
        starter_msg = (
            f"Ask me anything about your {coach_curr} spending, habits, or month-end outlook — or pick a prompt below."
            if sa["has_any_data"]
            else f"No {coach_curr} expenses are saved yet. Once you record transactions, ask me about your spending or savings."
        )
        st.session_state.coach_chat_history[coach_curr] = [
            {"role": "assistant", "content": starter_msg}
        ]

    with chat_top2:
        if len(st.session_state.coach_chat_history[coach_curr]) > 1:
            if st.button("Clear chat", key=f"clear_coach_chat_{coach_curr}", use_container_width=True):
                del st.session_state.coach_chat_history[coach_curr]
                st.rerun()

    suggested_questions = [
        "Where is my money going?",
        "Am I spending too much?",
        "Analyse my spending habits.",
        "How can I save money?",
        "Predict my month-end spending.",
        "Compare my spending with last month.",
    ]

    q_cols = st.columns(3)
    for idx, q_text in enumerate(suggested_questions):
        with q_cols[idx % 3]:
            if st.button(q_text, key=f"coach_quick_q_{coach_curr}_{idx}", use_container_width=True):
                st.session_state.coach_chat_history[coach_curr].append({"role": "user", "content": q_text})
                reply_text = _get_assistant_reply(q_text, coach_curr, ctx)
                st.session_state.coach_chat_history[coach_curr].append({"role": "assistant", "content": reply_text})
                st.rerun()

    chat_box = st.container(height=400, border=True)
    with chat_box:
        for msg in st.session_state.coach_chat_history[coach_curr]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_question = st.chat_input(
        f"Ask FinSmart AI about your {coach_curr} finances...",
        key=f"coach_chat_input_{coach_curr}"
    )
    if user_question and user_question.strip():
        clean_q = user_question.strip()
        st.session_state.coach_chat_history[coach_curr].append({"role": "user", "content": clean_q})
        reply_text = _get_assistant_reply(clean_q, coach_curr, ctx)
        st.session_state.coach_chat_history[coach_curr].append({"role": "assistant", "content": reply_text})
        st.rerun()