"""
FILE: agents/llm_agent.py
PURPOSE: Central Manager for Gemini AI Integration
ENHANCED: Uses google-generativeai to provide deep contextual insights, 
          with a graceful fallback if no API key is provided.
"""

import os
import streamlit as st
try:
    import google.generativeai as genai
except ImportError:
    genai = None

class LLMAgent:
    @staticmethod
    def get_api_key():
        """Retrieve API key from session state or environment variables."""
        return st.session_state.get("gemini_api_key", os.environ.get("GEMINI_API_KEY", ""))

    @staticmethod
    def is_ai_enabled():
        """Check if Agentic AI is available (package installed + key exists)."""
        return genai is not None and bool(LLMAgent.get_api_key().strip())

    @staticmethod
    def _init_genai():
        """Initializes the Gemini client."""
        api_key = LLMAgent.get_api_key().strip()
        if not api_key:
            raise ValueError("No Gemini API key found.")
        genai.configure(api_key=api_key)

    @staticmethod
    def generate_response(prompt, system_instruction=None, max_tokens=1000):
        """
        Sends a prompt to Gemini and returns the response.
        If AI is disabled, returns None.
        """
        if not LLMAgent.is_ai_enabled():
            return None

        try:
            LLMAgent._init_genai()
            # We use gemini-1.5-flash for fast, highly capable analysis
            model = genai.GenerativeModel(
                model_name='gemini-1.5-flash',
                system_instruction=system_instruction
            )
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.7,
                )
            )
            return response.text.strip()
        except Exception as e:
            st.warning(f"⚠️ Gemini API Error: {str(e)}")
            return None

    @staticmethod
    def generate_insights(df_stats_str, df_head_str):
        """Uses Gemini to generate profound insights based on dataset statistics."""
        if not LLMAgent.is_ai_enabled():
            return None

        sys_prompt = "You are an elite Data Scientist and Business Analyst. Provide 4-5 profound, actionable insights based on the data statistics provided. Focus on anomalies, trends, and extreme values. Keep each insight concise, using markdown bullet points and emojis. Do not output introductory filler."
        user_prompt = f"Dataset First 5 Rows:\n{df_head_str}\n\nDataset Statistics:\n{df_stats_str}\n\nAnalyze this data and provide insights."
        
        return LLMAgent.generate_response(user_prompt, system_instruction=sys_prompt)

    @staticmethod
    def generate_recommendations(df_stats_str, df_head_str):
        """Uses Gemini to generate strategic recommendations."""
        if not LLMAgent.is_ai_enabled():
            return None

        sys_prompt = "You are an elite Business Consultant and Data Strategist. Provide 4-5 highly actionable, strategic business or data quality recommendations based on the statistics provided. Use markdown bullet points and emojis. Do not output introductory filler."
        user_prompt = f"Dataset First 5 Rows:\n{df_head_str}\n\nDataset Statistics:\n{df_stats_str}\n\nProvide recommendations."
        
        return LLMAgent.generate_response(user_prompt, system_instruction=sys_prompt)

    @staticmethod
    def chat_with_data(query, df_stats_str, df_dtypes_str, chat_history):
        """Allows user to ask free-form questions about the data."""
        if not LLMAgent.is_ai_enabled():
            return "⚠️ Please enter a Gemini API Key in the sidebar to chat with your data."

        sys_prompt = (
            "You are an expert Data Analyst AI assistant. "
            "You are helping the user understand their dataset. "
            "You have access to the dataset schema and summary statistics. "
            "Answer the user's questions intelligently, concisely, and professionally. "
            "Format your answers using markdown."
        )
        
        # Build context
        context = f"Dataset Schema:\n{df_dtypes_str}\n\nDataset Statistics:\n{df_stats_str}\n\n"
        
        # Build conversation history
        history_str = ""
        for role, msg in chat_history[-4:]:  # keep last 4 messages for context
            history_str += f"{role}: {msg}\n"
            
        user_prompt = f"{context}Conversation History:\n{history_str}\nUser Query: {query}\nResponse:"
        
        return LLMAgent.generate_response(user_prompt, system_instruction=sys_prompt)
