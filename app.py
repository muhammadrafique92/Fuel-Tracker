import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from streamlit_folium import folium_static
import warnings
import json
import requests
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Fuel Pilferage Tracker", page_icon="⛽", layout="wide")

st.markdown("""
<style>
.main-header {font-size: 2rem; color: #2E86C1; text-align: center; margin-bottom: 1rem;}
.alert-high {background: #ffebee; border-left: 5px solid #f44336; padding: 0.8rem; margin: 0.3rem 0;}
.alert-medium {background: #fff3e0; border-left: 5px solid #ff9800; padding: 0.8rem; margin: 0.3rem 0;}
.alert-low {background: #e8f5e8; border-left: 5px solid #4caf50; padding: 0.8rem; margin: 0.3rem 0;}
.chat-box {background: #f8f9fa; border: 1px solid #dee2e6; padding: 0.8rem; border-radius: 5px;}
</style>
""", unsafe_allow_html=True)

class FuelPilferageTracker:
    def __init__(self):
        self.vehicle_data = None
        self.fuel_records = None
        self.site_coordinates = None
        self.processed_data = None
        self.analysis_results = None
        self.groq_api_key = None
        
    def set_groq_key(self, api_key):
        """Set GROQ API key for RAG queries"""
        self.groq_api_key = api_key
    
    def create_context_from_data(self):
        """Create context string from analysis results for RAG"""
        if not self.analysis_results:
            return "No analysis data available."
        
        context = f"""
Fuel Pilferage Analysis Results:
- Total Vehicle Records: {len(self.vehicle_data) if self.vehicle_data is not None else 0}
- Total Fuel Records: {len(self.fuel_records) if self.fuel_records is not None else 0}
- Total Sites: {len(self.site_coordinates) if self.site_coordinates is not None else 0}
- Fake Entries Found: {len(self.analysis_results.get('fake_entries', []))}
- Unauthorized Visits: {len(self.analysis_results.get('unauthorized_visits', []))}
- Suspicious Patterns: {len(self.analysis_results.get('suspicious_patterns', []))}
"""
        
        # Add sample data for context
        if self.analysis_results.get('fake_entries'):
            context += f"\nSample Fake Entries: {str(self.analysis_results['fake_entries'][:3])}"
        
        if self.analysis_results.get('unauthorized_visits'):
            context += f"\nSample Unauthorized Visits: {str(self.analysis_results['unauthorized_visits'][:3])}"
        
        return context
    
    def query_groq(self, user_query, context):
        """Query GROQ API with context"""
        if not self.groq_api_key:
            return "Please set GROQ API key to use RAG features."
        
        try:
            headers = {
                'Authorization': f'Bearer {self.groq_api_key}',
                'Content-Type': 'application/json'
            }
            
            messages = [
                {
                    "role": "system",
                    "content": f"You are a fuel pilferage analysis expert. Use this data context to answer questions: {context}. Provide concise, actionable responses."
                },
                {
                    "role": "user", 
                    "content": user_query
                }
            ]
            
            data = {
                "model": "mixtral-8x7b-32768",
                "messages": messages,
                "max_tokens": 500,
                "temperature": 0.3
            }
            
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()['choices'][0]['message']['content']
            else:
                return f"GROQ API Error: {response.status_code}"
                
        except Exception as e:
            return f"Error querying GROQ: {str(e)}"
    
    def process_rag_query(self, user_query):
        """Process user query with RAG system"""
        context = self.create_context_from_data()
        
        if self.groq_api_key:
            return self.query_groq(user_query, context)
        else:
            # Fallback to basic pattern matching
            query_lower = user_query.lower()
            
            if any(word in query_lower for word in ['summary', 'overview']):
                return f"Analysis Summary: Found {len(self.analysis_results.get('fake_entries', []))} fake entries and {len(self.analysis_results.get('unauthorized_visits', []))} unauthorized visits."
            
            elif any(word in query_lower for word in ['fake', 'fraud', 'suspicious']):
                fake_count = len(self.analysis_results.get('fake_entries', []))
                return f"Found {fake_count} suspicious fuel entries without corresponding vehicle visits."
            
            elif any(word in query_lower for word in ['unauthorized', 'theft']):
                unauth_count = len(self.analysis_results.get('unauthorized_visits', []))
                return f"Detected {unauth_count} unauthorized vehicle visits without fuel deliveries."
            
            else:
                return "Available queries: summary, fake entries, unauthorized visits, recommendations"
    
    def find_site_visits(self, proximity_radius=100):
        """Fast vectorized site visit calculation"""
        if self.vehicle_data is None or self.site_coordinates is None:
            return None
        
        try:
            # Find GPS coordinate columns
            vehicle_lat_col = next((col for col in self.vehicle_data.columns if 'lat' in col.lower()), None)
            vehicle_lon_col = next((col for col in self.vehicle_data.columns if 'lon' in col.lower()), None)
            vehicle_date_col = next((col for col in self.vehicle_data.columns if pd.api.types.is_datetime64_any_dtype(self.vehicle_data[col])), None)
            vehicle_id_col = next((col for col in self.vehicle_data.columns if 'vehicle' in col.lower() and 'id' in col.lower()), None)
            
            site_lat_col = next((col for col in self.site_coordinates.columns if 'lat' in col.lower()), None)
            site_lon_col = next((col for col in self.site_coordinates.columns if 'lon' in col.lower()), None)
            site_id_col = next((col for col in self.site_coordinates.columns if 'site' in col.lower()), None)
            
            if not all([vehicle_lat_col, vehicle_lon_col, site_lat_col, site_lon_col]):
                st.error("Required GPS columns not found")
                return None
            
            # Sample data for speed if too large
            max_vehicles = 2000  # Limit for performance
            vehicles = self.vehicle_data[
                self.vehicle_data[vehicle_lat_col].notna() &
                self.vehicle_data[vehicle_lon_col].notna() &
                (self.vehicle_data[vehicle_lat_col] != 0)
            ].copy()
            
            if len(vehicles) > max_vehicles:
                vehicles = vehicles.sample(n=max_vehicles)
                st.warning(f"Sampled {max_vehicles} vehicles for faster processing")
            
            sites = self.site_coordinates[
                self.site_coordinates[site_lat_col].notna() &
                self.site_coordinates[site_lon_col].notna()
            ].copy()
            
            if vehicles.empty or sites.empty:
                st.error("No valid GPS data found")
                return None
            
            # Vectorized distance calculation
            site_visits = []
            v_coords = vehicles[[vehicle_lat_col, vehicle_lon_col]].values
            s_coords = sites[[site_lat_col, site_lon_col]].values
            
            # Simple distance approximation (faster than geopy)
            for i, (_, vehicle) in enumerate(vehicles.iterrows()):
                v_lat, v_lon = v_coords[i]
                
                # Calculate distances to all sites at once
                lat_diff = s_coords[:, 0] - v_lat
                lon_diff = s_coords[:, 1] - v_lon
                distances = np.sqrt(lat_diff**2 + (lon_diff * np.cos(np.radians(v_lat)))**2) * 111000
                
                # Find nearby sites
                nearby = distances <= proximity_radius
                
                for j, is_nearby in enumerate(nearby):
                    if is_nearby:
                        site_row = sites.iloc[j]
                        site_visits.append({
                            'vehicle_id': vehicle.get(vehicle_id_col, 'Unknown'),
                            'site_id': site_row.get(site_id_col, f'Site_{j}'),
                            'visit_date': vehicle.get(vehicle_date_col),
                            'distance_meters': float(distances[j]),
                            'vehicle_lat': v_lat,
                            'vehicle_lon': v_lon,
                            'site_lat': s_coords[j, 0],
                            'site_lon': s_coords[j, 1]
                        })
            
            return pd.DataFrame(site_visits)
            
        except Exception as e:
            st.error(f"Error finding site visits: {str(e)}")
            return None

    def analyze_vehicle_patterns(self, proximity_radius=100):
        """Analyze vehicle movement patterns and detect anomalies"""
        if self.vehicle_data is None or self.fuel_records is None:
            return None
        
        st.info("Calculating site visits from GPS coordinates...")
        site_visits_df = self.find_site_visits(proximity_radius)
        
        if site_visits_df is None or site_visits_df.empty:
            st.error("No site visits found within the specified radius")
            return None
        
        st.success(f"Found {len(site_visits_df)} site visits within {proximity_radius}m radius")
        
        anomalies = {
            'fake_entries': [],
            'unauthorized_visits': [],
            'suspicious_patterns': [],
            'site_visits': site_visits_df
        }
        
        try:
            # Find fuel record columns
            fuel_date_col = next((col for col in self.fuel_records.columns if pd.api.types.is_datetime64_any_dtype(self.fuel_records[col])), None)
            fuel_site_col = next((col for col in self.fuel_records.columns if 'site' in col.lower()), None)
            
            if not fuel_date_col or not fuel_site_col:
                st.error("Required columns not found in fuel records")
                return None
            
            # Detect fake entries
            for _, fuel_record in self.fuel_records.iterrows():
                site_id = fuel_record.get(fuel_site_col, '')
                fuel_date = fuel_record.get(fuel_date_col)
                
                if pd.isna(fuel_date) or pd.isna(site_id):
                    continue
                
                same_date_visits = site_visits_df[
                    (site_visits_df['site_id'] == site_id) &
                    (site_visits_df['visit_date'].dt.date == fuel_date.date())
                ]
                
                if same_date_visits.empty:
                    fuel_amount = 0
                    for col in self.fuel_records.columns:
                        if any(keyword in col.lower() for keyword in ['amount', 'quantity', 'liter', 'litre']):
                            fuel_amount = fuel_record.get(col, 0)
                            break
                    
                    anomalies['fake_entries'].append({
                        'site_id': site_id,
                        'fuel_date': fuel_date.strftime('%Y-%m-%d'),
                        'fuel_amount': fuel_amount,
                        'risk_level': 'High'
                    })
            
            # Detect unauthorized visits
            for _, visit in site_visits_df.iterrows():
                site_id = visit['site_id']
                visit_date = visit['visit_date']
                
                if pd.isna(visit_date):
                    continue
                
                fuel_on_date = self.fuel_records[
                    (self.fuel_records[fuel_site_col] == site_id) &
                    (self.fuel_records[fuel_date_col].dt.date == visit_date.date())
                ]
                
                if fuel_on_date.empty:
                    anomalies['unauthorized_visits'].append({
                        'site_id': site_id,
                        'visit_date': visit_date.strftime('%Y-%m-%d'),
                        'vehicle_id': visit['vehicle_id'],
                        'distance_meters': visit['distance_meters'],
                        'risk_level': 'Medium'
                    })
            
            return anomalies
            
        except Exception as e:
            st.error(f"Error in analysis: {str(e)}")
            return None

    def generate_insights(self, anomalies):
        """Generate insights and recommendations"""
        if not anomalies:
            return None
        
        insights = {
            'total_fake_entries': len(anomalies['fake_entries']),
            'total_unauthorized_visits': len(anomalies['unauthorized_visits']),
            'high_risk_sites': [],
            'recommendations': []
        }
        
        # Identify high-risk sites
        all_anomaly_sites = []
        for fake_entry in anomalies['fake_entries']:
            all_anomaly_sites.append(fake_entry['site_id'])
        for unauth_visit in anomalies['unauthorized_visits']:
            all_anomaly_sites.append(unauth_visit['site_id'])
        
        if all_anomaly_sites:
            site_risk_count = pd.Series(all_anomaly_sites).value_counts()
            insights['high_risk_sites'] = site_risk_count.head(10).to_dict()
        
        # Generate recommendations
        if insights['total_fake_entries'] > 0:
            insights['recommendations'].append("Implement GPS tracking verification for fuel deliveries")
        if insights['total_unauthorized_visits'] > 0:
            insights['recommendations'].append("Install security cameras at high-risk cell sites")
        if len(insights['high_risk_sites']) > 0:
            insights['recommendations'].append("Conduct physical audits at frequently flagged sites")
        
        return insights
        
    def load_data(self, vehicle_file, fuel_file, coordinates_file):
        try:
            self.vehicle_data = pd.read_excel(vehicle_file)
            self.fuel_records = pd.read_excel(fuel_file)
            self.site_coordinates = pd.read_excel(coordinates_file)
            return True, "Data loaded successfully"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def preprocess_data(self):
        try:
            for df in [self.vehicle_data, self.fuel_records, self.site_coordinates]:
                if df is not None:
                    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
            
            date_keywords = ['date', 'time', 'timestamp']
            for df in [self.vehicle_data, self.fuel_records]:
                if df is not None:
                    for col in df.columns:
                        if any(kw in col for kw in date_keywords):
                            df[col] = pd.to_datetime(df[col], errors='coerce')
            return True, "Preprocessing completed"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def haversine_vectorized(self, v_coords, s_coords):
        """Fast vectorized distance calculation"""
        v_lat, v_lon = np.radians(v_coords[:, 0]), np.radians(v_coords[:, 1])
        s_lat, s_lon = np.radians(s_coords[:, 0]), np.radians(s_coords[:, 1])
        
        dlat = s_lat[None, :] - v_lat[:, None]
        dlon = s_lon[None, :] - v_lon[:, None]
        
        a = np.sin(dlat/2)**2 + np.cos(v_lat[:, None]) * np.cos(s_lat[None, :]) * np.sin(dlon/2)**2
        return 6371000 * 2 * np.arcsin(np.sqrt(a))

    def analyze(self, radius=100):
        if self.vehicle_data is None or self.fuel_records is None or self.site_coordinates is None:
            return None
        
        try:
            # Auto-detect columns
            v_lat = next((c for c in self.vehicle_data.columns if 'lat' in c.lower()), None)
            v_lon = next((c for c in self.vehicle_data.columns if 'lon' in c.lower()), None)
            v_date = next((c for c in self.vehicle_data.columns if pd.api.types.is_datetime64_any_dtype(self.vehicle_data[c])), None)
            v_id = next((c for c in self.vehicle_data.columns if 'vehicle' in c.lower() and 'id' in c.lower()), None)
            
            f_date = next((c for c in self.fuel_records.columns if pd.api.types.is_datetime64_any_dtype(self.fuel_records[c])), None)
            f_site = next((c for c in self.fuel_records.columns if 'site' in c.lower()), None)
            f_amount = next((c for c in self.fuel_records.columns if any(kw in c.lower() for kw in ['amount', 'liter'])), None)
            
            s_lat = next((c for c in self.site_coordinates.columns if 'lat' in c.lower()), None)
            s_lon = next((c for c in self.site_coordinates.columns if 'lon' in c.lower()), None)
            s_id = next((c for c in self.site_coordinates.columns if 'site' in c.lower()), None)
            
            if not all([v_lat, v_lon, v_date, f_date, f_site, s_lat, s_lon, s_id]):
                st.error("Required columns missing")
                return None
            
            # Clean data
            vehicles = self.vehicle_data[
                self.vehicle_data[v_lat].notna() & 
                self.vehicle_data[v_lon].notna() &
                self.vehicle_data[v_date].notna() & 
                (self.vehicle_data[v_lat] != 0)
            ].copy()
            
            fuels = self.fuel_records[
                self.fuel_records[f_date].notna() & 
                self.fuel_records[f_site].notna()
            ].copy()
            
            sites = self.site_coordinates[
                self.site_coordinates[s_lat].notna() & 
                self.site_coordinates[s_id].notna()
            ].copy()
            
            # Create site lookup
            site_dict = {row[s_id]: (row[s_lat], row[s_lon]) for _, row in sites.iterrows()}
            
            genuine, suspicious, unauthorized = [], [], []
            
            # Analyze fuel records
            progress = st.progress(0)
            for i, (_, fuel) in enumerate(fuels.iterrows()):
                site_id, fuel_date = fuel[f_site], fuel[f_date]
                amount = fuel.get(f_amount, 0)
                
                if site_id not in site_dict:
                    suspicious.append({'site_id': site_id, 'date': fuel_date.strftime('%Y-%m-%d'), 
                                     'amount': amount, 'reason': 'Site not found'})
                    continue
                
                site_coords = np.array([site_dict[site_id]])
                same_day = vehicles[vehicles[v_date].dt.date == fuel_date.date()]
                
                if same_day.empty:
                    suspicious.append({'site_id': site_id, 'date': fuel_date.strftime('%Y-%m-%d'),
                                     'amount': amount, 'reason': 'No vehicle data'})
                    continue
                
                v_coords = same_day[[v_lat, v_lon]].values
                distances = self.haversine_vectorized(v_coords, site_coords).flatten()
                
                if np.any(distances <= radius):
                    min_idx = np.argmin(distances)
                    vehicle_id = same_day.iloc[min_idx].get(v_id, 'Unknown')
                    genuine.append({'site_id': site_id, 'date': fuel_date.strftime('%Y-%m-%d'),
                                  'amount': amount, 'vehicle_id': vehicle_id, 'distance': float(distances[min_idx])})
                else:
                    suspicious.append({'site_id': site_id, 'date': fuel_date.strftime('%Y-%m-%d'),
                                     'amount': amount, 'reason': f'Min distance: {np.min(distances):.1f}m'})
                
                progress.progress((i + 1) / len(fuels))
            
            # Quick unauthorized visit check (sample for speed)
            fuel_dates = set()
            for _, f in fuels.iterrows():
                try:
                    fuel_dates.add((f[f_site], f[f_date].date()))
                except:
                    continue
            
            sample_size = min(500, len(vehicles))
            vehicle_sample = vehicles.sample(n=sample_size) if len(vehicles) > sample_size else vehicles
            
            if len(site_dict) > 0:
                site_coords_all = np.array([site_dict[sid] for sid in site_dict.keys()])
                site_ids = list(site_dict.keys())
                
                for _, v in vehicle_sample.iterrows():
                    try:
                        if pd.isna(v[v_date]):
                            continue
                        v_coords = np.array([[v[v_lat], v[v_lon]]])
                        distances = self.haversine_vectorized(v_coords, site_coords_all).flatten()
                        near_sites = np.where(distances <= radius)[0]
                        
                        for site_idx in near_sites:
                            site_id = site_ids[site_idx]
                            if (site_id, v[v_date].date()) not in fuel_dates:
                                unauthorized.append({
                                    'site_id': site_id, 'date': v[v_date].strftime('%Y-%m-%d'),
                                    'vehicle_id': v.get(v_id, 'Unknown'), 'distance': float(distances[site_idx])
                                })
                    except:
                        continue
            
            progress.empty()
            
            self.results = {
                'genuine': genuine, 'suspicious': suspicious, 'unauthorized': unauthorized,
                'stats': {
                    'total': len(fuels), 'genuine_count': len(genuine), 'suspicious_count': len(suspicious),
                    'unauthorized_count': len(unauthorized), 'rate': (len(genuine)/len(fuels)*100) if fuels else 0
                }
            }
            return self.results
            
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            return None
    
    def query(self, q):
        if not self.results:
            return "Run analysis first"
        
        stats = self.results['stats']
        q = q.lower()
        
        if 'summary' in q or 'stats' in q:
            return f"Total: {stats['total']} | Genuine: {stats['genuine_count']} ({stats['rate']:.1f}%) | Suspicious: {stats['suspicious_count']} | Unauthorized: {stats['unauthorized_count']}"
        elif 'fake' in q or 'suspicious' in q:
            return f"Found {stats['suspicious_count']} suspicious entries" + (". Main issues: missing vehicles at sites" if stats['suspicious_count'] > 0 else "")
        elif 'unauthorized' in q:
            return f"Found {stats['unauthorized_count']} unauthorized visits" + (". Vehicles at sites without deliveries" if stats['unauthorized_count'] > 0 else "")
        elif 'genuine' in q:
            return f"Found {stats['genuine_count']} genuine deliveries ({stats['rate']:.1f}% verification rate)"
        else:
            return "Ask: 'summary', 'fake entries', 'unauthorized visits', or 'genuine entries'"

def main():
    st.markdown('<h1 class="main-header">Fuel Pilferage Tracker with RAG</h1>', unsafe_allow_html=True)
    
    tracker = get_tracker()
    
    # GROQ API Key input
    with st.sidebar:
        st.header("🔧 Configuration")
        groq_key = st.text_input("GROQ API Key (optional)", type="password", 
                                help="Enter GROQ API key for enhanced RAG queries")
        if groq_key:
            tracker.set_groq_key(groq_key)
    
    # File uploads with better error handling
    st.sidebar.header("📁 Upload Files")
    
    st.sidebar.write("**Step 1:** Upload Vehicle GPS Data")
    vehicle_file = st.sidebar.file_uploader(
        "Vehicle Tracking Report", 
        type=['xlsx', 'xls', 'csv'],
        help="Excel or CSV file with GPS coordinates and timestamps"
    )
    
    st.sidebar.write("**Step 2:** Upload Fuel Records")  
    fuel_file = st.sidebar.file_uploader(
        "Fuel Delivery Records", 
        type=['xlsx', 'xls', 'csv'],
        help="Excel or CSV file with fuel delivery information"
    )
    
    st.sidebar.write("**Step 3:** Upload Site Coordinates")
    coordinates_file = st.sidebar.file_uploader(
        "Site Coordinates", 
        type=['xlsx', 'xls', 'csv'],
        help="Excel or CSV file with site locations"
    )
    
    if vehicle_file and fuel_file and coordinates_file:
        with st.spinner("Loading data..."):
            success, message = tracker.load_data(vehicle_file, fuel_file, coordinates_file)
            
            if success:
                st.success(message)
                
                preprocess_success, preprocess_message = tracker.preprocess_data()
                if preprocess_success:
                    st.info(preprocess_message)
                    
                    # Quick metrics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Vehicle Records", len(tracker.vehicle_data))
                    col2.metric("Fuel Records", len(tracker.fuel_records))
                    col3.metric("Sites", len(tracker.site_coordinates))
                    
                    # Analysis
                    st.header("🔍 Analysis")
                    proximity_radius = st.slider("Proximity Radius (meters)", 50, 500, 100, 25)
                    
                    if st.button("Run Analysis", type="primary"):
                        with st.spinner("Analyzing..."):
                            anomalies = tracker.analyze_vehicle_patterns(proximity_radius)
                            
                            if anomalies:
                                tracker.analysis_results = anomalies  # Store for RAG
                                insights = tracker.generate_insights(anomalies)
                                
                                # Key metrics
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.markdown(f"""
                                    <div class="alert-low">
                                        <h3>✅ Genuine Visits</h3>
                                        <h2>{len(anomalies.get('site_visits', []))}</h2>
                                        <p>Verified GPS proximity</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                                
                                with col2:
                                    st.markdown(f"""
                                    <div class="alert-high">
                                        <h3>🚨 Fake Entries</h3>
                                        <h2>{insights['total_fake_entries']}</h2>
                                        <p>No vehicle visits</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                                
                                with col3:
                                    st.markdown(f"""
                                    <div class="alert-medium">
                                        <h3>⚠️ Unauthorized</h3>
                                        <h2>{insights['total_unauthorized_visits']}</h2>
                                        <p>No fuel delivery</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                                
                                # RAG Query Interface with persistent state
                                st.header("🤖 RAG Query System")
                                
                                # Initialize session state for query responses
                                if 'query_history' not in st.session_state:
                                    st.session_state.query_history = []
                                
                                col1, col2 = st.columns([3, 1])
                                with col1:
                                    user_query = st.text_input(
                                        "Ask about your analysis:",
                                        placeholder="e.g., What are the main fraud patterns? Which sites need investigation?",
                                        help="Ask questions about your fuel pilferage analysis results",
                                        key="user_query_input"
                                    )
                                
                                with col2:
                                    st.write("")  # Spacing
                                    st.write("")  # Spacing
                                    query_button = st.button("🔍 Query", type="secondary")
                                
                                # Process query
                                if query_button and user_query:
                                    with st.spinner("Processing query..."):
                                        response = tracker.process_rag_query(user_query)
                                        # Store in session state
                                        st.session_state.query_history.append({
                                            'query': user_query,
                                            'response': response
                                        })
                                
                                # Display latest response
                                if st.session_state.query_history:
                                    latest = st.session_state.query_history[-1]
                                    st.markdown(f"""
                                    <div class="chat-box">
                                        <h4>💬 Q: {latest['query']}</h4>
                                        <p><strong>A:</strong> {latest['response']}</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                                
                                # Quick query buttons with immediate responses
                                st.write("**Quick Queries:**")
                                qcol1, qcol2, qcol3, qcol4 = st.columns(4)
                                
                                with qcol1:
                                    if st.button("📊 Summary", key="summary_btn"):
                                        with st.spinner("Getting summary..."):
                                            response = tracker.process_rag_query("Give me a summary of the analysis")
                                            st.session_state.query_history.append({
                                                'query': 'Summary',
                                                'response': response
                                            })
                                            st.rerun()
                                
                                with qcol2:
                                    if st.button("🚨 Fraud Analysis", key="fraud_btn"):
                                        with st.spinner("Analyzing fraud..."):
                                            response = tracker.process_rag_query("What fake entries were found and what patterns do you see?")
                                            st.session_state.query_history.append({
                                                'query': 'Fraud Analysis',
                                                'response': response
                                            })
                                            st.rerun()
                                
                                with qcol3:
                                    if st.button("⚠️ Security Issues", key="security_btn"):
                                        with st.spinner("Checking security..."):
                                            response = tracker.process_rag_query("What unauthorized visits were detected?")
                                            st.session_state.query_history.append({
                                                'query': 'Security Issues',
                                                'response': response
                                            })
                                            st.rerun()
                                
                                with qcol4:
                                    if st.button("💡 Recommendations", key="recommendations_btn"):
                                        with st.spinner("Getting recommendations..."):
                                            response = tracker.process_rag_query("What are your recommendations to prevent fuel theft?")
                                            st.session_state.query_history.append({
                                                'query': 'Recommendations',
                                                'response': response
                                            })
                                            st.rerun()
                                
                                # Show query history
                                if len(st.session_state.query_history) > 1:
                                    with st.expander("📜 Query History"):
                                        for i, item in enumerate(reversed(st.session_state.query_history[:-1])):
                                            st.write(f"**Q{len(st.session_state.query_history)-i-1}:** {item['query']}")
                                            st.write(f"**A:** {item['response']}")
                                            st.write("---")
                                
                                # Clear history button
                                if st.session_state.query_history:
                                    if st.button("🗑️ Clear Query History", key="clear_history"):
                                        st.session_state.query_history = []
                                        st.rerun()
                                
                                # Results display
                                st.header("📊 Detailed Results")
                                tab1, tab2, tab3 = st.tabs(["Fake Entries", "Unauthorized Visits", "Suspicious Patterns"])
                                
                                with tab1:
                                    if anomalies['fake_entries']:
                                        df = pd.DataFrame(anomalies['fake_entries'])
                                        st.dataframe(df, use_container_width=True)
                                        
                                        if 'fuel_amount' in df.columns:
                                            fig = px.bar(df.groupby('site_id')['fuel_amount'].sum().reset_index(),
                                                       x='site_id', y='fuel_amount', title="Suspicious Entries by Site")
                                            st.plotly_chart(fig, use_container_width=True)
                                    else:
                                        st.success("No fake entries detected!")
                                
                                with tab2:
                                    if anomalies['unauthorized_visits']:
                                        df = pd.DataFrame(anomalies['unauthorized_visits'])
                                        st.dataframe(df, use_container_width=True)
                                        
                                        fig = px.bar(df.groupby('site_id').size().reset_index(name='count'),
                                                   x='site_id', y='count', title="Unauthorized Visits by Site")
                                        st.plotly_chart(fig, use_container_width=True)
                                    else:
                                        st.success("No unauthorized visits detected!")
                                
                                with tab3:
                                    if anomalies.get('suspicious_patterns'):
                                        df = pd.DataFrame(anomalies['suspicious_patterns'])
                                        st.dataframe(df, use_container_width=True)
                                    else:
                                        st.info("No suspicious patterns detected.")
                            
                            else:
                                st.error("Analysis failed. Check data format.")
                
                else:
                    st.error(preprocess_message)
            else:
                st.error(message)
    
    else:
        st.info("Upload Excel files: Vehicle GPS, Fuel records, Site coordinates")
        
        with st.expander("📖 Data Format & RAG Features"):
            st.markdown("""
            **Required Excel Files:**
            - Vehicle: latitude, longitude, timestamp, vehicle_id
            - Fuel: site_id, fueling_date, fuel_amount  
            - Sites: site_id, latitude, longitude
            
            **RAG Query Examples:**
            - "What sites have the most fraud?"
            - "Which vehicles made unauthorized visits?"
            - "What patterns do you see in the data?"
            - "How can we improve security?"
            """)

@st.cache_data
def get_tracker():
    return FuelPilferageTracker()

if __name__ == "__main__":
    main()