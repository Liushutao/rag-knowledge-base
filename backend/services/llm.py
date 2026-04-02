"""
LLM Service - OpenAI GPT integration
Author: Liushutao
"""

import openai
from typing import Optional


class LLMService:
    """Service for LLM interactions"""
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        self.client = openai.OpenAI(api_key=api_key) if api_key else None
        self.model = model
        self.default_system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
Always cite your sources using [Source N] notation where N refers to the source number.
If you're unsure or the answer isn't in the context, say so clearly."""
    
    def generate(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        max_tokens: int = 1000,
        temperature: float = 0.7
    ) -> str:
        """
        Generate a response using the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt override
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
            
        Returns:
            Generated text response
        """
        if not self.client:
            return self._mock_response(prompt)
        
        try:
            messages = []
            
            if system_prompt or self.default_system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt or self.default_system_prompt
                })
            
            messages.append({
                "role": "user", 
                "content": prompt
            })
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"I'm sorry, I encountered an error while generating a response: {str(e)}"
    
    def _mock_response(self, prompt: str) -> str:
        """Generate a mock response for testing without API key"""
        return (
            "This is a demo response. To enable full functionality, "
            "please configure your OpenAI API key in the .env file.\n\n"
            f"Your question was: {prompt[:100]}...\n\n"
            "With the API key configured, I would search through your documents "
            "and provide an accurate answer with source citations."
        )
