import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from fuzzywuzzy import process
import plotly.express as px
import plotly.graph_objects as go

# Set page configuration
st.set_page_config(page_title="Laptop Recommender", page_icon="💻", layout="wide")

# Custom CSS with consolidated styles
st.markdown("""
    <style>
    body { background-color: #1e1e2f; color: white; }
    .stApp { background-color: #1e1e2f; }
    .main { padding: 1rem; }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #2c2c44;
        border-radius: 4px;
        color: white;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FF4B4B !important;
        color: white !important;
    }
    
    /* Card and content styles */
    .card {
        background-color: #2c2c44;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .laptop-title {
        color: #FF4B4B;
        font-weight: bold;
        font-size: 18px;
        margin-bottom: 10px;
    }
    .price-tag {
        background-color: #FF4B4B;
        color: white;
        padding: 5px 10px;
        border-radius: 15px;
        display: inline-block;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .spec-item {
        background-color: #1e1e2f;
        padding: 5px 10px;
        border-radius: 5px;
        margin-right: 5px;
        display: inline-block;
        margin-bottom: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Load and preprocess data
@st.cache_data
def load_data():
    df = pd.read_csv("Flipkart-Laptops.csv")
    
    # Remove duplicates based on product name and description
    df = df.drop_duplicates(subset=['Product Name', 'Description'], keep='first')
    
    # Basic preprocessing
    df["Product Name"] = df["Product Name"].fillna("").astype(str)
    df["Reviews"] = df["Reviews"].fillna("NIL").astype(str)
    df["Description"] = df["Description"].fillna("").astype(str)
    df["Brand"] = df["Product Name"].apply(lambda x: x.split()[0] if x else "Unknown")
    
    # Normalize descriptions
    df["Description"] = df["Description"].str.replace(r'\s+', ' ', regex=True).str.strip()
    
    # Extract numeric price
    df["Price_Numeric"] = df["Discount price"].str.replace("₹", "").str.replace(",", "").str.replace("?", "")
    df["Price_Numeric"] = pd.to_numeric(df["Price_Numeric"], errors="coerce")
    
    # TF-IDF vectorization for recommendation
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df["Product Name"] + " " + df["Description"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return df, cosine_sim

# Utility functions
def get_product_idx_fuzzy(name, df):
    """Find product by fuzzy matching"""
    names = df["Product Name"].tolist()
    match, score = process.extractOne(name, names)
    if score >= 60:
        return df[df["Product Name"] == match].index[0]
    return None

def review_sort_key(item):
    """Key function for sorting by reviews"""
    revs = str(item.get("Reviews", "")).strip().lower()
    if revs == "nil" or revs.startswith("0") or revs == "":
        return -1
    try:
        return int(revs.split()[0].replace(",", ""))
    except:
        return -1

# Recommendation engine
def recommend_laptops(product_name, df, cosine_sim, num_recommendations=5, selected_brand="Any", price_range=None, sort_by="relevance"):
    product_name = product_name.strip().lower()
    filtered_df = df.copy()
    
    # Apply filters
    if price_range:
        min_price, max_price = price_range
        filtered_df = filtered_df[(filtered_df["Price_Numeric"] >= min_price) & 
                                 (filtered_df["Price_Numeric"] <= max_price)]
    
    if selected_brand != "Any":
        filtered_df = filtered_df[filtered_df['Brand'].str.lower() == selected_brand.lower()]
        
    if filtered_df.empty:
        st.error("No laptops match your filter criteria.")
        return []
        
    # Handle filter-only search (no product name)
    if not product_name:
        if sort_by == "price_low":
            results = filtered_df.sort_values("Price_Numeric").head(num_recommendations).to_dict(orient="records")
        elif sort_by == "price_high":
            results = filtered_df.sort_values("Price_Numeric", ascending=False).head(num_recommendations).to_dict(orient="records")
        elif sort_by == "reviews":
            results = filtered_df.to_dict(orient="records")
            results = sorted(results, key=review_sort_key, reverse=True)[:num_recommendations]
        else:
            results = filtered_df.head(num_recommendations).to_dict(orient="records")
        
        return results

    # Handle product name search with similarity
    idx = get_product_idx_fuzzy(product_name, df)
    if idx is None:
        st.error("🚫 No matching laptops found.")
        return []

    # Get similarity scores and recommend products
    similarity_scores = list(enumerate(cosine_sim[idx]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)[1:num_recommendations+10]
    indices = [i[0] for i in similarity_scores]
    
    # Apply filters to recommendations
    recommended_df = df.iloc[indices].copy()
    
    if selected_brand != "Any":
        recommended_df = recommended_df[recommended_df['Brand'].str.lower() == selected_brand.lower()]
    
    if price_range:
        min_price, max_price = price_range
        recommended_df = recommended_df[(recommended_df["Price_Numeric"] >= min_price) & 
                                      (recommended_df["Price_Numeric"] <= max_price)]
    
    if recommended_df.empty:
        st.warning("No similar laptops match your filter criteria.")
        return []
    
    # Sort according to preference
    if sort_by == "price_low":
        recommended_df = recommended_df.sort_values("Price_Numeric")
    elif sort_by == "price_high":
        recommended_df = recommended_df.sort_values("Price_Numeric", ascending=False)
    elif sort_by == "reviews":
        recommendations = recommended_df.to_dict(orient="records")
        recommendations = sorted(recommendations, key=review_sort_key, reverse=True)
        return recommendations[:num_recommendations]
    
    # Remove duplicates from final recommendations
    seen = set()
    unique_results = []
    for item in recommended_df.head(num_recommendations*2).to_dict(orient="records"):
        identifier = (item['Product Name'], item['Description'])
        if identifier not in seen:
            seen.add(identifier)
            unique_results.append(item)
            if len(unique_results) >= num_recommendations:
                break
    
    return unique_results

# Visualization functions
def generate_price_chart(df, selected_brand="Any"):
    """Generate price distribution histogram"""
    chart_df = df if selected_brand == "Any" else df[df['Brand'].str.lower() == selected_brand.lower()]
    
    fig = px.histogram(
        chart_df, 
        x="Price_Numeric",
        nbins=20,
        title="Price Distribution",
        labels={"Price_Numeric": "Price (₹)"},
        color_discrete_sequence=["#FF4B4B"]
    )
    
    fig.update_layout(
        plot_bgcolor="#1e1e2f",
        paper_bgcolor="#1e1e2f",
        font_color="white",
        margin=dict(l=10, r=10, b=10, t=40),
        height=300
    )
    
    return fig

def generate_brand_chart(df):
    """Generate brand market share chart"""
    brand_counts = df['Brand'].value_counts().head(8)
    
    fig = px.pie(
        values=brand_counts.values,
        names=brand_counts.index,
        title="Top Laptop Brands",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    
    fig.update_layout(
        plot_bgcolor="#1e1e2f",
        paper_bgcolor="#1e1e2f",
        font_color="white",
        margin=dict(l=10, r=10, b=10, t=40),
        height=300
    )
    
    return fig

# Load data
df, cosine_sim = load_data()

# App header
st.markdown("""
    <div style='text-align: center; padding: 20px 0px;'>
        <h1 style='color: #FF4B4B; font-weight: 900; font-size: 36px; margin-bottom: 5px;'>
            💻 Laptop Genius
        </h1>
        <p style='color: #cccccc; font-size: 16px;'>Your smart assistant for finding the perfect laptop</p>
    </div>
""", unsafe_allow_html=True)

# Main tabs
tabs = st.tabs(["🔍 Find Laptops", "📊 Market Insights", "ℹ️ About"])

# Sidebar filters (shared across tabs)
st.sidebar.markdown("## 🔧 Filters")

# Price range slider
min_price = int(df["Price_Numeric"].min())
max_price = int(df["Price_Numeric"].max())
price_range = st.sidebar.slider(
    "Price Range (₹)",
    min_price, max_price, (min_price, max_price)
)

# Brand filter
brand_list = ["Any"] + sorted(df["Brand"].dropna().unique().tolist())
selected_brand = st.sidebar.selectbox("Brand", brand_list)

# Sort options
sort_options = {
    "relevance": "Relevance",
    "price_low": "Price: Low to High",
    "price_high": "Price: High to Low",
    "reviews": "Most Reviewed"
}
sort_by = st.sidebar.selectbox("Sort By", list(sort_options.keys()), format_func=lambda x: sort_options[x])

# Number of recommendations
num_recommendations = st.sidebar.slider("Number of Results", 3, 10, 5)

# Tab 1: Find Laptops
with tabs[0]:
    # Search interface
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    
    # Search field and button
    col1, col2 = st.columns([3, 1])
    with col1:
        product_name = st.text_input("Enter laptop name, specs or keywords", placeholder="E.g., Gaming laptop, 16GB RAM, i7 processor")
    with col2:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    
    # Quick suggestion chips
    st.markdown("<p style='margin-top: 10px; margin-bottom: 5px; color: #cccccc;'>Popular searches:</p>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    
    quick_searches = {
        "Gaming Laptop": col1.button("Gaming Laptop"),
        "Office Laptop": col2.button("Office Laptop"),
        "16GB RAM": col3.button("16GB RAM"),
        "SSD Storage": col4.button("SSD Storage")
    }
    
    # Handle quick search button clicks
    for search_term, clicked in quick_searches.items():
        if clicked:
            product_name = search_term
            search_button = True
            
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Display recommendations when search button is clicked
    if search_button or product_name:
        with st.spinner("Finding the best laptops for you..."):
            results = recommend_laptops(
                product_name, 
                df, 
                cosine_sim, 
                num_recommendations=num_recommendations, 
                selected_brand=selected_brand,
                price_range=price_range,
                sort_by=sort_by
            )
            
        if results:
            st.markdown(f"### 🎯 Found {len(results)} laptops for you")
            
            seen_products = set()
            for item in results:
                product_id = (item['Product Name'], item['Description'])
                if product_id in seen_products:
                    continue
                seen_products.add(product_id)
                
                # Create a card for each laptop
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                
                # Two columns layout
                col1, col2 = st.columns([2, 3])
                
                with col1:
                    # Placeholder for image
                    st.image("https://www.computerhope.com/cdn/computer-laptop.jpg", width=200)
                    
                    # Price and review information
                    actual_price = item.get('Actual price', '').replace("?", "").replace("₹", "").strip()
                    discount_price = item.get('Discount price', '').replace("?", "").replace("₹", "").strip()
                    stars = item.get('Stars', 'N/A')
                    
                    st.markdown(f"⭐ **{stars}** • 🗣️ **{item.get('Reviews', 'N/A')}** reviews")
                    st.markdown(f"""
                        <div class='price-tag'>₹{discount_price}</div>
                        <div style='text-decoration: line-through; color: gray; display: inline-block; margin-left: 10px;'>₹{actual_price}</div>
                    """, unsafe_allow_html=True)
                    
                    # Link to product
                    if "Link" in item:
                        st.markdown(f"[View on Flipkart]({item.get('Link', '#')})")
                
                with col2:
                    # Product name and specs
                    st.markdown(f"<div class='laptop-title'>{item['Product Name']}</div>", unsafe_allow_html=True)
                    
                    # Display key specs
                    description = item.get('Description', '')
                    specs = description.split(',')
                    
                    st.markdown("<div style='margin-bottom: 10px;'>", unsafe_allow_html=True)
                    for spec in specs[:4]:  # Show first 4 specs
                        if spec.strip():
                            st.markdown(f"<span class='spec-item'>{spec.strip()}</span>", unsafe_allow_html=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Expandable details section
                    with st.expander("See full specifications"):
                        st.write(description)
                
                st.markdown("</div>", unsafe_allow_html=True)
    else:
        # Initial state
        st.markdown("""
            <div style='text-align: center; padding: 40px 20px; color: #cccccc;'>
                <img src='https://img.icons8.com/fluency/96/000000/laptop-search.png' style='margin-bottom: 20px;'>
                <h3>Enter a laptop name or specifications above to get started</h3>
                <p>Or use the filters in the sidebar to browse by brand and price range</p>
            </div>
        """, unsafe_allow_html=True)

# Tab 2: Market Insights
with tabs[1]:
    st.markdown("## 📊 Market Insights")
    
    # Two charts side by side
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(generate_price_chart(df, selected_brand), use_container_width=True)
        
    with col2:
        st.plotly_chart(generate_brand_chart(df), use_container_width=True)
    
    # Statistics card
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### 📈 Laptop Market Statistics")
    
    # Three metric columns
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    
    with stat_col1:
        avg_price = int(df["Price_Numeric"].mean())
        st.metric("Average Price", f"₹{avg_price:,}")
        
    with stat_col2:
        median_price = int(df["Price_Numeric"].median())
        st.metric("Median Price", f"₹{median_price:,}")
        
    with stat_col3:
        top_brand = df['Brand'].value_counts().index[0]
        st.metric("Most Popular Brand", top_brand)
    
    st.markdown("</div>", unsafe_allow_html=True)

# Tab 3: About
with tabs[2]:
    st.markdown("## About Laptop Genius")
    st.markdown("""
    <div class='card'>
        <h3>How it works</h3>
        <p>Laptop Genius uses natural language processing and machine learning to recommend laptops based on your preferences. 
        The system analyzes product names, descriptions, and specifications to find the best matches for your search.</p>
        
        <h3>Features</h3>
        <ul>
            <li>Search by laptop name or specific features</li>
            <li>Filter by brand and price range</li>
            <li>Sort results by relevance, price, or popularity</li>
            <li>View detailed specifications and comparisons</li>
            <li>Market insights and trends visualization</li>
        </ul>
        
        <h3>Data Source</h3>
        <p>The data used in this application is from Flipkart's laptop listings.</p>
    </div>
    """, unsafe_allow_html=True)