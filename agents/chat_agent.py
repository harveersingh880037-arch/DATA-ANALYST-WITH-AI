"""
FILE: agents/chat_agent.py
PURPOSE: Manages conversation between the user and their data.
"""

from agents.llm_agent import LLMAgent

class ChatAgent:
    @staticmethod
    def chat(query, df, chat_history):
        """
        Sends the user's query along with the dataset schema and summary
        to the LLMAgent.
        """
        # Prepare context
        df_stats_str = df.describe(include='all').T.to_string()
        
        # Prepare schema
        dtypes_df = df.dtypes.reset_index()
        dtypes_df.columns = ['Column', 'Type']
        df_dtypes_str = dtypes_df.to_string(index=False)
        
        response = LLMAgent.chat_with_data(query, df_stats_str, df_dtypes_str, chat_history)
        return response
