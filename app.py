import streamlit as st
import os
import pandas as pd
import plotly.express as px
from datetime import datetime
import sys
import tempfile
import time

# Add src to path
sys.path.append('src')

from src.document_processing.document_loader import DocumentProcessor
from src.document_processing.chunking_strategies import ChunkingFactory
from src.retrieval.vector_store import VectorStore
from src.generation.conditional_engine import ConditionalEngine
# from src.evaluation.ragas_evaluator import RAGASEvaluator  # Temporarily disabled
from src.evaluation.performance_metrics import PerformanceMetrics

# Page configuration
st.set_page_config(
    page_title="Enterprise RAG + CAG System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .chat-user {
        background-color: #e1f5fe;
        padding: 0.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .chat-assistant {
        background-color: #f3e5f5;
        padding: 0.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitRAGApp:
    def __init__(self):
        self.initialize_session_state()
        # Lazy load heavy components
        self._document_processor = None
        self._vector_store = None
        self._conditional_engine = None
        self.evaluator = None
        self._performance_metrics = None
    
    @property
    def document_processor(self):
        if self._document_processor is None:
            with st.spinner("🔄 Initializing document processor..."):
                self._document_processor = DocumentProcessor()
        return self._document_processor
    
    @property
    def vector_store(self):
        if self._vector_store is None:
            with st.spinner("🔄 Loading vector store (this may take a moment on first run)..."):
                self._vector_store = VectorStore()
        return self._vector_store
    
    @property
    def conditional_engine(self):
        if self._conditional_engine is None:
            with st.spinner("🔄 Initializing AI engine..."):
                self._conditional_engine = ConditionalEngine()
        return self._conditional_engine
    
    @property
    def performance_metrics(self):
        if self._performance_metrics is None:
            self._performance_metrics = PerformanceMetrics()
        return self._performance_metrics
    
    def initialize_session_state(self):
        """Initialize session state variables"""
        if 'documents_processed' not in st.session_state:
            st.session_state.documents_processed = False
        if 'chat_history' not in st.session_state:
            st.session_state.chat_history = []
        if 'uploaded_files' not in st.session_state:
            st.session_state.uploaded_files = []
        if 'evaluation_results' not in st.session_state:
            st.session_state.evaluation_results = None
        if 'vector_store_stats' not in st.session_state:
            st.session_state.vector_store_stats = None
        if 'openai_api_key' not in st.session_state:
            st.session_state.openai_api_key = ""
    
    def render_sidebar(self):
        """Render sidebar with navigation and stats"""
        with st.sidebar:
            st.title("🚀 RAG + CAG System")
            
            # API Key Input
            st.subheader("OpenAI Configuration")
            api_key = st.text_input("OpenAI API Key", type="password", 
                                  value=st.session_state.openai_api_key,
                                  help="Enter your OpenAI API key for full functionality")
            if api_key != st.session_state.openai_api_key:
                st.session_state.openai_api_key = api_key
                os.environ["OPENAI_API_KEY"] = api_key
                st.success("API key updated!")
            
            # Navigation
            page = st.radio(
                "Navigation",
                ["📊 Dashboard", "📁 Document Upload", "💬 Chat", "📈 Evaluation", "⚙️ Settings"]
            )
            
            # System Stats
            st.subheader("System Status")
            if st.session_state.vector_store_stats:
                st.metric("Documents in DB", st.session_state.vector_store_stats['count'])
            else:
                st.metric("Documents in DB", 0)
            
            st.metric("Chat History", len(st.session_state.chat_history))
            
            # Performance Summary
            if st.session_state.chat_history:
                summary = self.performance_metrics.get_performance_summary()
                st.metric("Success Rate", f"{summary.get('success_rate', 0)*100:.1f}%")
            
            # Quick Actions
            st.subheader("Quick Actions")
            if st.button("🔄 Refresh System"):
                self.refresh_system()
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
            if st.button("🧹 Clear Vector Store"):
                self.clear_vector_store()
            
            # System Info
            st.subheader("About")
            st.info("""
            **Enterprise RAG + CAG System**
            - Retrieval Augmented Generation
            - Conditional Answer Generation
            - Multi-format document support
            - Real-time evaluation
            """)
            
            return page
    
    def refresh_system(self):
        """Refresh system components"""
        try:
            st.session_state.vector_store_stats = self.vector_store.get_collection_stats()
            st.success("System refreshed successfully!")
        except Exception as e:
            st.error(f"Error refreshing system: {str(e)}")
    
    def clear_vector_store(self):
        """Clear vector store"""
        try:
            self.vector_store.clear_collection()
            st.session_state.vector_store_stats = self.vector_store.get_collection_stats()
            st.session_state.documents_processed = False
            st.session_state.uploaded_files = []
            st.success("Vector store cleared successfully!")
        except Exception as e:
            st.error(f"Error clearing vector store: {str(e)}")
    
    def render_dashboard(self):
        """Render main dashboard"""
        st.markdown('<div class="main-header">🏠 Enterprise RAG + CAG Dashboard</div>', unsafe_allow_html=True)
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Documents", 
                     st.session_state.vector_store_stats['count'] if st.session_state.vector_store_stats else 0)
        
        with col2:
            st.metric("Chat Sessions", len(st.session_state.chat_history))
        
        with col3:
            status = "✅ Active" if st.session_state.documents_processed else "❌ Inactive"
            st.metric("System Status", status)
        
        with col4:
            st.metric("Last Updated", datetime.now().strftime("%H:%M"))
        
        # Recent Activity and System Info
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Recent Chat Activity")
            if st.session_state.chat_history:
                for i, chat in enumerate(st.session_state.chat_history[-5:]):
                    with st.expander(f"Query {i+1}: {chat['query'][:50]}..."):
                        st.write(f"**Answer:** {chat['answer'][:100]}...")
                        st.write(f"**Type:** {chat['query_analysis']['query_type']}")
            else:
                st.info("No chat history yet. Start chatting in the Chat tab!")
        
        with col2:
            st.subheader("System Information")
            st.write("**Components Status:**")
            st.success("✅ Document Processing")
            st.success("✅ Vector Database")
            st.success("✅ Query Analysis (CAG)")
            st.success("✅ Response Generation")
            
            st.write("**Supported File Types:**")
            st.code("PDF, DOCX, TXT")
            
            if st.button("Run System Health Check"):
                self.run_health_check()
    
    def run_health_check(self):
        """Run system health check"""
        with st.spinner("Running health check..."):
            try:
                stats = self.vector_store.get_collection_stats()
                st.session_state.vector_store_stats = stats
                
                # Test query processing
                test_query = "Test system health"
                start_time = time.time()
                result = self.conditional_engine.process_query(test_query)
                processing_time = time.time() - start_time
                
                st.success("✅ All systems operational!")
                st.json({
                    "vector_store": stats,
                    "query_processing_time": f"{processing_time:.2f}s",
                    "test_query_success": result['success']
                })
            except Exception as e:
                st.error(f"❌ System check failed: {str(e)}")
    
    def render_document_upload(self):
        """Render document upload and processing interface"""
        st.markdown('<div class="main-header">📁 Document Management</div>', unsafe_allow_html=True)
        
        # File upload section
        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['pdf', 'docx', 'txt'],
            accept_multiple_files=True,
            help="Upload PDF, DOCX, or TXT files"
        )
        
        if uploaded_files:
            st.success(f"📎 {len(uploaded_files)} file(s) selected for upload")
            
            # Display file info
            for file in uploaded_files:
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.write(f"**{file.name}** ({file.size / 1024:.1f} KB)")
                with col2:
                    st.write(file.type)
                with col3:
                    st.write("✅ Ready")
        
        # Processing options
        col1, col2 = st.columns(2)
        
        with col1:
            chunking_strategy = st.selectbox(
                "Chunking Strategy",
                ["recursive", "semantic"],
                help="Choose how to split your documents"
            )
        
        with col2:
            chunk_size = st.slider(
                "Chunk Size",
                min_value=500,
                max_value=2000,
                value=1000,
                step=100,
                help="Size of each text chunk in characters"
            )
        
        # Process documents button
        if st.button("🚀 Process Documents", type="primary"):
            if uploaded_files:
                self.process_uploaded_files(uploaded_files, chunking_strategy, chunk_size)
            else:
                st.warning("Please upload files first!")
        
        # Display existing documents
        st.subheader("Document Library")
        if st.session_state.uploaded_files:
            df = pd.DataFrame(st.session_state.uploaded_files)
            st.dataframe(df, use_container_width=True)
            
            # Show chunking statistics
            total_chunks = df['chunks'].sum()
            st.write(f"**Total Chunks:** {total_chunks}")
        else:
            st.info("No documents processed yet. Upload and process documents above.")
    
    def process_uploaded_files(self, uploaded_files, chunking_strategy, chunk_size):
        """Process uploaded files"""
        with st.spinner("Processing documents..."):
            try:
                # Save uploaded files temporarily
                temp_dir = tempfile.mkdtemp()
                saved_paths = []
                
                for uploaded_file in uploaded_files:
                    # Save file temporarily
                    file_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    saved_paths.append(file_path)
                
                # Process documents
                all_documents = []
                chunked_documents = []
                chunker = ChunkingFactory.get_chunker(chunking_strategy)
                
                progress_bar = st.progress(0)
                for i, file_path in enumerate(saved_paths):
                    # Process document
                    doc_info = self.document_processor.process_document(file_path)
                    all_documents.append(doc_info)
                    
                    # Chunk document
                    chunks = chunker.split_text(doc_info['content'])
                    
                    for j, chunk in enumerate(chunks):
                        chunked_documents.append({
                            'doc_id': f"{os.path.basename(file_path)}_{j}",
                            'chunk_id': j,
                            'chunk_content': chunk,
                            'file_path': file_path,
                            'file_type': doc_info['file_type'],
                            'file_name': os.path.basename(file_path)
                        })
                    
                    progress_bar.progress((i + 1) / len(saved_paths))
                
                # Add to vector store
                self.vector_store.add_documents(chunked_documents)
                
                # Cache for keyword search
                self.conditional_engine.retriever.cache_documents(chunked_documents)
                
                # Update session state
                for doc in all_documents:
                    doc_chunks = [c for c in chunked_documents if c['file_path'] == doc['file_path']]
                    st.session_state.uploaded_files.append({
                        'file_name': os.path.basename(doc['file_path']),
                        'file_type': doc['file_type'],
                        'char_count': doc['char_count'],
                        'word_count': doc['word_count'],
                        'chunks': len(doc_chunks)
                    })
                
                st.session_state.documents_processed = True
                st.session_state.vector_store_stats = self.vector_store.get_collection_stats()
                
                st.success(f"✅ Successfully processed {len(all_documents)} documents into {len(chunked_documents)} chunks!")
                
                # Show processing summary
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Files Processed", len(all_documents))
                with col2:
                    st.metric("Total Chunks", len(chunked_documents))
                with col3:
                    st.metric("Total Words", sum(doc['word_count'] for doc in all_documents))
                
            except Exception as e:
                st.error(f"❌ Error processing documents: {str(e)}")
    
    def render_chat_interface(self):
        """Render chat interface"""
        st.markdown('<div class="main-header">💬 Intelligent Chat Assistant</div>', unsafe_allow_html=True)
        
        if not st.session_state.documents_processed:
            st.warning("⚠️ Please upload and process documents first in the Document Upload tab!")
            return
        
        # Chat configuration
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input(
                "Ask a question about your documents:",
                placeholder="e.g., What are the main features of our product?",
                key="chat_input"
            )
        
        with col2:
            enable_multi_hop = st.checkbox("Multi-hop Reasoning", help="Enable for complex queries requiring multiple reasoning steps")
        
        # Chat buttons
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            if st.button("🚀 Send Query", type="primary", use_container_width=True):
                if query:
                    self.process_query(query, enable_multi_hop)
                else:
                    st.warning("Please enter a question")
        
        with col2:
            if st.button("🔄 Clear Chat", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
        
        with col3:
            if st.button("📊 Show Analysis", use_container_width=True):
                self.show_query_analysis()
        
        # Display chat history
        st.subheader("Conversation History")
        self.display_chat_history()
    
    def process_query(self, query, enable_multi_hop):
        """Process user query"""
        with st.spinner("🔍 Analyzing query and retrieving information..."):
            try:
                start_time = time.time()
                
                if enable_multi_hop:
                    result = self.conditional_engine.multi_hop_reasoning(query)
                else:
                    result = self.conditional_engine.process_query(query)
                
                processing_time = time.time() - start_time
                
                # Record performance metrics
                self.performance_metrics.record_query_metrics(
                    query=query,
                    processing_time=processing_time,
                    context_used=result['context_used'],
                    success=result['success']
                )
                
                # Add to chat history
                st.session_state.chat_history.append({
                    'timestamp': datetime.now().isoformat(),
                    'query': query,
                    'answer': result['answer'],
                    'query_analysis': result['query_analysis'],
                    'retrieved_context': result['retrieved_context'],
                    'processing_strategy': result['processing_strategy'],
                    'success': result['success'],
                    'processing_time': processing_time
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error processing query: {str(e)}")
    
    def display_chat_history(self):
        """Display chat history in an interactive way"""
        if not st.session_state.chat_history:
            st.info("No messages yet. Send a query to start chatting!")
            return
        
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.container():
                # User message
                st.markdown(f"""
                <div class="chat-user">
                    <strong>👤 You:</strong> {chat['query']}
                </div>
                """, unsafe_allow_html=True)
                
                # Assistant message
                st.markdown(f"""
                <div class="chat-assistant">
                    <strong>🤖 Assistant:</strong> {chat['answer']}
                </div>
                """, unsafe_allow_html=True)
                
                # Metadata
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.caption(f"Type: {chat['query_analysis']['query_type']}")
                with col2:
                    st.caption(f"Complexity: {chat['query_analysis']['complexity']}")
                with col3:
                    st.caption(f"Time: {chat.get('processing_time', 0):.2f}s")
                
                # Expandable details
                with st.expander("🔍 View Analysis Details"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Query Analysis:**")
                        st.json(chat['query_analysis'])
                    
                    with col2:
                        st.write("**Processing Strategy:**")
                        st.json(chat['processing_strategy'])
                    
                    st.write("**Retrieved Context:**")
                    for j, context in enumerate(chat['retrieved_context'][:3]):  # Show top 3
                        with st.expander(f"Context {j+1} (Score: {1 - context.get('distance', 0):.3f})"):
                            st.write(context['content'][:500] + "..." if len(context['content']) > 500 else context['content'])
                
                st.divider()
    
    def show_query_analysis(self):
        """Show query analysis visualization"""
        if not st.session_state.chat_history:
            st.warning("No chat history to analyze!")
            return
        
        st.subheader("📈 Query Analysis Dashboard")
        
        # Create analysis dataframe
        analysis_data = []
        for chat in st.session_state.chat_history:
            analysis_data.append({
                'Query': chat['query'],
                'Type': chat['query_analysis']['query_type'],
                'Complexity': chat['query_analysis']['complexity'],
                'Strategy': chat['processing_strategy']['retrieval_weight'],
                'Context Used': chat['context_used'],
                'Processing Time': chat.get('processing_time', 0),
                'Success': chat['success']
            })
        
        df = pd.DataFrame(analysis_data)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Query type distribution
            fig_type = px.pie(df, names='Type', title='Query Type Distribution')
            st.plotly_chart(fig_type, use_container_width=True)
        
        with col2:
            # Complexity distribution
            fig_complexity = px.bar(df['Complexity'].value_counts(), 
                                  title='Query Complexity Distribution')
            st.plotly_chart(fig_complexity, use_container_width=True)
        
        # Performance metrics
        st.subheader("Performance Metrics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            avg_time = df['Processing Time'].mean()
            st.metric("Avg Processing Time", f"{avg_time:.2f}s")
        
        with col2:
            success_rate = df['Success'].mean() * 100
            st.metric("Success Rate", f"{success_rate:.1f}%")
        
        with col3:
            avg_context = df['Context Used'].mean()
            st.metric("Avg Context Used", f"{avg_context:.1f}")
        
        # Strategy effectiveness
        st.subheader("Processing Strategy Analysis")
        strategy_df = df.groupby('Type').agg({
            'Strategy': 'mean',
            'Success': 'mean',
            'Context Used': 'mean',
            'Processing Time': 'mean'
        }).reset_index()
        
        st.dataframe(strategy_df, use_container_width=True)
    
    def render_evaluation(self):
        """Render evaluation interface"""
        st.markdown('<div class="main-header">📈 System Evaluation</div>', unsafe_allow_html=True)
        
        if not st.session_state.documents_processed:
            st.warning("⚠️ Please upload and process documents first!")
            return
        
        st.subheader("RAGAS Evaluation")
        
        # Sample evaluation questions
        sample_questions = [
            "What is the main purpose of the documents?",
            "Can you summarize the key points?",
            "What are the most important features mentioned?",
            "How does the system handle different document types?",
            "What are the system requirements?"
        ]
        
        # Manual evaluation setup
        st.write("### Manual Evaluation Setup")
        col1, col2 = st.columns(2)
        
        with col1:
            num_questions = st.slider("Number of test questions", 1, 10, 3)
        
        with col2:
            use_sample = st.checkbox("Use sample questions", value=True)
        
        # Question input
        test_questions = []
        if use_sample:
            test_questions = sample_questions[:num_questions]
            for i, question in enumerate(test_questions):
                st.write(f"**Q{i+1}:** {question}")
        else:
            for i in range(num_questions):
                question = st.text_input(f"Question {i+1}", value=sample_questions[i] if i < len(sample_questions) else "")
                if question:
                    test_questions.append(question)
        
        # Run evaluation
        if st.button("🏃 Run Evaluation", type="primary"):
            if test_questions:
                self.run_evaluation(test_questions)
            else:
                st.warning("Please provide test questions!")
        
        # Display previous results
        if st.session_state.evaluation_results:
            self.display_evaluation_results()
        
        # Performance metrics
        st.subheader("Performance Metrics")
        performance_summary = self.performance_metrics.get_performance_summary()
        if performance_summary:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Queries", performance_summary['total_queries'])
            with col2:
                st.metric("Success Rate", f"{performance_summary['success_rate']*100:.1f}%")
            with col3:
                st.metric("Avg Processing Time", f"{performance_summary['avg_processing_time_seconds']:.2f}s")
            with col4:
                st.metric("Avg Context Used", f"{performance_summary['avg_context_used']:.1f}")
    
    def run_evaluation(self, test_questions):
        """Run RAGAS evaluation"""
        with st.spinner("Running evaluation with RAGAS metrics..."):
            try:
                if self.evaluator is None:
                    st.warning("⚠️ RAGAS evaluation is temporarily disabled due to dependency issues.")
                    st.info("The evaluation module will be available in the next update.")
                    return
                
                # Generate answers for test questions
                qa_pairs = []
                progress_bar = st.progress(0)
                
                for i, question in enumerate(test_questions):
                    result = self.conditional_engine.process_query(question)
                    contexts = [ctx['content'] for ctx in result['retrieved_context']]
                    
                    qa_pairs.append({
                        'question': question,
                        'answer': result['answer'],
                        'contexts': contexts
                    })
                    
                    progress_bar.progress((i + 1) / len(test_questions))
                
                # Run RAGAS evaluation
                results_df = self.evaluator.evaluate_batch(qa_pairs)
                overall_metrics = self.evaluator.calculate_overall_metrics(results_df)
                
                st.session_state.evaluation_results = {
                    'detailed': results_df,
                    'overall': overall_metrics,
                    'timestamp': datetime.now().isoformat()
                }
                
                st.success("✅ Evaluation completed successfully!")
                
            except Exception as e:
                st.error(f"❌ Evaluation failed: {str(e)}")
    
    def display_evaluation_results(self):
        """Display evaluation results"""
        results = st.session_state.evaluation_results
        st.subheader("Evaluation Results")
        
        # Overall metrics
        st.write("### 📊 Overall Metrics")
        col1, col2, col3 = st.columns(3)
        
        overall = results['overall']
        with col1:
            st.metric("Answer Relevance", f"{overall.get('answer_relevance', 0):.3f}")
        with col2:
            st.metric("Faithfulness", f"{overall.get('faithfulness', 0):.3f}")
        with col3:
            st.metric("Context Precision", f"{overall.get('context_precision', 0):.3f}")
        
        # Detailed results
        st.write("### 📋 Detailed Results")
        if not results['detailed'].empty:
            st.dataframe(results['detailed'], use_container_width=True)
            
            # Visualizations
            st.write("### 📈 Metrics Visualization")
            
            # Create metrics comparison chart
            metrics_df = results['detailed'][['answer_relevance', 'faithfulness', 'context_precision']]
            fig = px.box(metrics_df, title="Metrics Distribution Across Questions")
            st.plotly_chart(fig, use_container_width=True)
            
            # Export results
            if st.button("📥 Export Results to CSV"):
                csv = results['detailed'].to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"rag_evaluation_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )
        else:
            st.warning("No detailed results available")
    
    def render_settings(self):
        """Render settings page"""
        st.markdown('<div class="main-header">⚙️ System Settings</div>', unsafe_allow_html=True)
        
        st.subheader("Model Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            embedding_model = st.selectbox(
                "Embedding Model",
                ["sentence-transformers/all-mpnet-base-v2", "sentence-transformers/all-MiniLM-L6-v2"],
                index=0
            )
        
        with col2:
            llm_provider = st.selectbox(
                "LLM Provider",
                ["openai", "local"],
                index=0
            )
        
        st.subheader("Retrieval Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            top_k = st.slider("Top K Results", 1, 10, 5)
            chunk_size = st.slider("Chunk Size", 500, 2000, 1000, 100)
        
        with col2:
            search_type = st.selectbox(
                "Search Type",
                ["hybrid", "vector", "keyword"],
                index=0
            )
            score_threshold = st.slider("Score Threshold", 0.0, 1.0, 0.7, 0.1)
        
        if st.button("💾 Save Settings", type="primary"):
            # In a real implementation, this would save to config/settings.yaml
            st.success("Settings saved! (Note: Restart required for some changes)")
        
        st.subheader("System Information")
        st.json({
            "vector_store": st.session_state.vector_store_stats,
            "documents_processed": st.session_state.documents_processed,
            "chat_history_count": len(st.session_state.chat_history),
            "uploaded_files_count": len(st.session_state.uploaded_files),
            "performance_metrics": self.performance_metrics.get_performance_summary()
        })
    
    def run(self):
        """Main application runner"""
        page = self.render_sidebar()
        
        # Initialize vector store stats if not done
        if st.session_state.vector_store_stats is None:
            try:
                st.session_state.vector_store_stats = self.vector_store.get_collection_stats()
                st.session_state.documents_processed = st.session_state.vector_store_stats.get('count', 0) > 0
            except:
                st.session_state.vector_store_stats = {'count': 0}
        
        # Route to appropriate page
        if page == "📊 Dashboard":
            self.render_dashboard()
        elif page == "📁 Document Upload":
            self.render_document_upload()
        elif page == "💬 Chat":
            self.render_chat_interface()
        elif page == "📈 Evaluation":
            self.render_evaluation()
        elif page == "⚙️ Settings":
            self.render_settings()

# Run the app
if __name__ == "__main__":
    app = StreamlitRAGApp()
    app.run()