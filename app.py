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
from PIL import Image

import database
import sample_data
from ml_classifier import classifier, predict_category
from ocr_processor import process_receipt_image, CURRENCY_SYMBOLS
from forecaster import forecast_month_end_spending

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
            "🧠 ML Category Classifier"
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
        st.markdown("Real-time spending overview computed directly from stored SQLite database records.")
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
        if description and description.strip():
            suggested_cat, confidence, _ = predict_category(description)

        # Pre-select recommended category while still allowing manual override
        selected_cat_index = sample_data.EXPENSE_CATEGORIES.index(suggested_cat) if suggested_cat in sample_data.EXPENSE_CATEGORIES else 0
        category = st.selectbox(
            "Category (AI Recommended)",
            options=sample_data.EXPENSE_CATEGORIES,
            index=selected_cat_index,
            key=f"manual_cat_select_{suggested_cat}"
        )

    if description and description.strip():
        st.info(f"🤖 **Live AI Recommendation:** `{suggested_cat}` (Confidence: **{confidence * 100:.1f}%**)")

    if st.button("💾 Save Expense to Database", type="primary", use_container_width=True):
        if not description or not description.strip():
            st.error("Please enter a description for the expense.")
        elif amount <= 0:
            st.error(f"Please enter a valid amount greater than {manual_sym}0.")
        else:
            new_id = database.add_expense(
                expense_date=str(expense_date),
                amount=amount,
                category=category,
                description=description,
                source="manual",
                currency=manual_curr
            )
            st.success(f"✅ Expense successfully saved with ID #{new_id} ({manual_curr} {manual_sym}{amount:,.2f})!")
            st.balloons()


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
        image = Image.open(uploaded_file)

        # Cache OCR result by unique file signature to avoid expensive CPU re-runs
        file_signature = f"{uploaded_file.name}_{uploaded_file.size}"
        if (
            "ocr_cache_sig" not in st.session_state 
            or st.session_state.ocr_cache_sig != file_signature
            or "line_items" not in st.session_state.get("ocr_result", {})
            or "currency" not in st.session_state.get("ocr_result", {})
        ):
            with st.spinner("🔍 Running EasyOCR text extraction and regex parser..."):
                st.session_state.ocr_result = process_receipt_image(image)
                st.session_state.ocr_cache_sig = file_signature

        ocr_result = st.session_state.ocr_result

        col_img, col_proc = st.columns([1, 1])
        with col_img:
            st.image(image, caption="Uploaded Receipt Image", use_container_width=True)

        with col_proc:
            st.success("✅ Real OCR extraction complete!")
            st.caption(f"Lines of text identified: **{len(ocr_result['lines'])}**")
            st.caption(f"Suggested Category: **{ocr_result['suggested_category']}** ({ocr_result['category_confidence']*100:.1f}% confidence)")
            st.caption(f"Detected Currency: **{ocr_result.get('currency', 'INR')}** ({ocr_result.get('currency_symbol', '₹')})")

        st.markdown('<div class="section-header">✏️ Review & Edit Extracted Details Before Saving</div>', unsafe_allow_html=True)
        st.markdown("Confirm or modify the extracted values below prior to writing to the database:")

        # Currency Ambiguity Warning
        if not ocr_result.get("currency_detected", True):
            st.warning("⚠️ **Notice:** Currency was not clearly identified or appears ambiguous on this receipt. Please verify and confirm the currency before saving.")

        # Clear alert if date was not detected on receipt
        if not ocr_result.get("date_detected", True):
            st.warning("⚠️ **Notice:** No date was detected on this receipt image. Please select and confirm the date manually below.")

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
                        key="ocr_edit_currency"
                    )
                edit_symbol = CURRENCY_SYMBOLS.get(edit_currency, edit_currency)

                with c_col2:
                    edit_amount = st.number_input(
                        f"Extracted Amount ({edit_symbol})",
                        min_value=0.01,
                        max_value=500000.0,
                        value=float(ocr_result["amount"]) if float(ocr_result["amount"]) > 0 else 10.0,
                        step=5.0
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
                edit_date = st.date_input(date_label, value=default_date)

            with col2:
                # Description field (editable)
                edit_desc = st.text_input(
                    "Extracted Description / Merchant",
                    value=ocr_result["description"]
                )
                # Category suggestion (editable dropdown)
                suggested = ocr_result["suggested_category"]
                cat_idx = sample_data.EXPENSE_CATEGORIES.index(suggested) if suggested in sample_data.EXPENSE_CATEGORIES else 0
                edit_category = st.selectbox(
                    f"Category (AI Recommendation: {suggested})",
                    options=sample_data.EXPENSE_CATEGORIES,
                    index=cat_idx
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

            save_ocr_btn = st.form_submit_button("💾 Confirm & Save Extracted Expense to Database", use_container_width=True)

            if save_ocr_btn:
                if edit_amount <= 0:
                    st.error("Please enter a valid expense amount greater than 0.")
                else:
                    new_id = database.add_expense(
                        expense_date=str(edit_date),
                        amount=edit_amount,
                        category=edit_category,
                        description=edit_desc.strip() if edit_desc and edit_desc.strip() else "Receipt Expense",
                        source="ocr",
                        currency=edit_currency
                    )
                    st.success(f"✅ Successfully saved OCR receipt expense with ID #{new_id} ({edit_currency} {edit_symbol}{edit_amount:,.2f})!")
                    st.balloons()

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
            filtered_df = filtered_df[filtered_df["description"].str.contains(search_query.strip(), case=False, na=False)]

        st.caption(f"Showing **{len(filtered_df)}** of **{len(df)}** total transactions.")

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
                    if database.delete_expense(del_id):
                        st.success(f"Transaction #{del_id} deleted successfully.")
                        st.rerun()
                    else:
                        st.error(f"Transaction #{del_id} not found.")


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

        res_col1, res_col2 = st.columns([1, 1])
        with res_col1:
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
    result = forecast_month_end_spending(currency=forecast_curr)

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
                <div class="metric-title">Actual Spend to Date ({forecast_curr})</div>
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
            f"Forecast window through **{result['month_end']}** | "
            f"80% Uncertainty Range for Month-End Total: "
            f"**{curr_sym}{result['estimated_month_end_low']:,.2f}** – "
            f"**{curr_sym}{result['estimated_month_end_high']:,.2f}** ({forecast_curr})"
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