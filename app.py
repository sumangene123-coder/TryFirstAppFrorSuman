"""
Dataset Summarizer - Web UI
A shareable web application to analyze and summarize datasets

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Page configuration
st.set_page_config(
    page_title="Dataset Summarizer",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">📊 Dataset Summarizer</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload your data and get instant insights</p>', unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=['csv', 'xlsx', 'xls'],
    help="Upload a CSV or Excel file to analyze"
)

if uploaded_file is not None:
    # Load data
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        st.success(f"✅ Successfully loaded: {uploaded_file.name}")
        
        # Sidebar options
        st.sidebar.header("📋 Analysis Options")
        show_raw_data = st.sidebar.checkbox("Show raw data", value=False)
        show_stats = st.sidebar.checkbox("Show statistics", value=True)
        show_missing = st.sidebar.checkbox("Show missing values", value=True)
        show_correlations = st.sidebar.checkbox("Show correlations", value=True)
        show_distributions = st.sidebar.checkbox("Show distributions", value=True)
        
        # Main content
        tabs = st.tabs(["📋 Overview", "🔢 Statistics", "📊 Visualizations", "💾 Export"])
        
        # TAB 1: Overview
        with tabs[0]:
            st.header("Dataset Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Rows", f"{df.shape[0]:,}")
            with col2:
                st.metric("Total Columns", df.shape[1])
            with col3:
                st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            with col4:
                st.metric("Missing Cells", f"{df.isnull().sum().sum():,}")
            
            st.subheader("Column Information")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes.values,
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values,
                'Unique Values': [df[col].nunique() for col in df.columns]
            })
            st.dataframe(col_info, use_container_width=True)
            
            if show_raw_data:
                st.subheader("Raw Data Preview")
                st.dataframe(df.head(100), use_container_width=True)
        
        # TAB 2: Statistics
        with tabs[1]:
            st.header("Statistical Analysis")
            
            if show_stats:
                # Numerical columns
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    st.subheader("📈 Numerical Columns")
                    st.dataframe(df[numeric_cols].describe(), use_container_width=True)
                
                # Categorical columns
                cat_cols = df.select_dtypes(include=['object', 'category']).columns
                if len(cat_cols) > 0:
                    st.subheader("📝 Categorical Columns")
                    for col in cat_cols:
                        with st.expander(f"{col}"):
                            st.write(f"**Unique values:** {df[col].nunique()}")
                            st.write("**Value counts:**")
                            st.dataframe(
                                df[col].value_counts().head(10).to_frame(),
                                use_container_width=True
                            )
            
            if show_missing:
                st.subheader("🔍 Missing Values Analysis")
                missing = df.isnull().sum()
                missing_pct = 100 * missing / len(df)
                missing_df = pd.DataFrame({
                    'Column': missing.index,
                    'Missing Count': missing.values,
                    'Percentage': missing_pct.values
                })
                missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(
                    'Missing Count', ascending=False
                )
                
                if len(missing_df) > 0:
                    st.dataframe(missing_df, use_container_width=True)
                else:
                    st.success("✅ No missing values detected!")
            
            if show_correlations:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:
                    st.subheader("🔗 Correlation Analysis")
                    corr_matrix = df[numeric_cols].corr()
                    st.dataframe(corr_matrix.style.background_gradient(cmap='coolwarm', axis=None), 
                               use_container_width=True)
                    
                    # High correlations
                    high_corr = []
                    for i in range(len(corr_matrix.columns)):
                        for j in range(i+1, len(corr_matrix.columns)):
                            if abs(corr_matrix.iloc[i, j]) > 0.7:
                                high_corr.append({
                                    'Column 1': corr_matrix.columns[i],
                                    'Column 2': corr_matrix.columns[j],
                                    'Correlation': corr_matrix.iloc[i, j]
                                })
                    
                    if high_corr:
                        st.write("**High correlations (|r| > 0.7):**")
                        for item in high_corr:
                            st.write(f"- {item['Column 1']} ↔ {item['Column 2']}: {item['Correlation']:.3f}")
        
        # TAB 3: Visualizations
        with tabs[2]:
            st.header("Data Visualizations")
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            if show_distributions and len(numeric_cols) > 0:
                st.subheader("📊 Distribution Plots")
                
                # Column selector
                selected_cols = st.multiselect(
                    "Select columns to visualize:",
                    options=list(numeric_cols),
                    default=list(numeric_cols[:min(4, len(numeric_cols))])
                )
                
                if selected_cols:
                    n_cols = min(len(selected_cols), 2)
                    n_rows = (len(selected_cols) + n_cols - 1) // n_cols
                    
                    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
                    if len(selected_cols) == 1:
                        axes = [axes]
                    else:
                        axes = axes.flatten()
                    
                    for idx, col in enumerate(selected_cols):
                        df[col].hist(bins=30, ax=axes[idx], edgecolor='black', color='skyblue')
                        axes[idx].set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
                        axes[idx].set_xlabel(col)
                        axes[idx].set_ylabel('Frequency')
                        axes[idx].grid(alpha=0.3)
                    
                    # Hide extra subplots
                    for idx in range(len(selected_cols), len(axes)):
                        axes[idx].axis('off')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
            
            if len(numeric_cols) > 1:
                st.subheader("🔥 Correlation Heatmap")
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', 
                           center=0, fmt='.2f', square=True, ax=ax)
                ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
            
            # Missing values chart
            if df.isnull().sum().sum() > 0:
                st.subheader("🚨 Missing Values Chart")
                fig, ax = plt.subplots(figsize=(10, 6))
                missing_data = df.isnull().sum()
                missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
                missing_data.plot(kind='bar', ax=ax, color='coral', edgecolor='black')
                ax.set_title('Missing Values by Column', fontsize=14, fontweight='bold')
                ax.set_xlabel('Column')
                ax.set_ylabel('Missing Count')
                ax.grid(axis='y', alpha=0.3)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                st.pyplot(fig)
        
        # TAB 4: Export
        with tabs[3]:
            st.header("Export Summary Report")
            
            # Generate text summary
            buffer = io.StringIO()
            buffer.write("=" * 70 + "\n")
            buffer.write("DATASET SUMMARY REPORT\n")
            buffer.write("=" * 70 + "\n\n")
            buffer.write(f"File: {uploaded_file.name}\n")
            buffer.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")
            buffer.write(f"Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
            
            buffer.write("COLUMN INFORMATION:\n")
            buffer.write(str(df.dtypes) + "\n\n")
            
            buffer.write("NUMERICAL SUMMARY:\n")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                buffer.write(str(df[numeric_cols].describe()) + "\n\n")
            
            buffer.write("MISSING VALUES:\n")
            missing = df.isnull().sum()
            buffer.write(str(missing[missing > 0]) + "\n\n")
            
            summary_text = buffer.getvalue()
            
            st.download_button(
                label="📥 Download Summary Report (TXT)",
                data=summary_text,
                file_name=f"summary_{uploaded_file.name.split('.')[0]}.txt",
                mime="text/plain"
            )
            
            # Preview
            st.subheader("Report Preview")
            st.text(summary_text)
    
    except Exception as e:
        st.error(f"❌ Error loading file: {str(e)}")
        st.info("Please make sure your file is a valid CSV or Excel file.")

else:
    # Instructions when no file is uploaded
    st.info("👆 Upload a CSV or Excel file to get started!")
    
    st.markdown("""
    ### What you'll get:
    
    - **📋 Overview**: Dataset shape, memory usage, column types
    - **🔢 Statistics**: Descriptive statistics for all columns
    - **📊 Visualizations**: Distribution plots, correlation heatmaps
    - **💾 Export**: Download a summary report
    
    ### Supported formats:
    - CSV files (.csv)
    - Excel files (.xlsx, .xls)
    
    ### Features:
    - ✅ Automatic data type detection
    - ✅ Missing value analysis
    - ✅ Correlation analysis
    - ✅ Interactive visualizations
    - ✅ Downloadable reports
    """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #666;'>Built with Streamlit | Upload your data to begin analysis</p>",
    unsafe_allow_html=True
)
