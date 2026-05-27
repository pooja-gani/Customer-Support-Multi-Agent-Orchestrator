"""
Base tool classes for Customer Support Squad
"""

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from pydantic import BaseModel, Field

from core.config import settings
from core.exceptions import ToolExecutionError
from schemas.tool_schemas import ToolResult, ToolCall


class BaseTool(ABC):
    """Base class for all tools"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.execution_count = 0
        self.total_execution_time = 0.0
        self.error_count = 0
    
    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters"""
        pass
    
    @abstractmethod
    def get_schema(self) -> Dict[str, Any]:
        """Get the tool schema for validation"""
        pass
    
    async def safe_execute(self, **kwargs) -> ToolResult:
        """Execute tool with error handling and timing"""
        start_time = time.time()
        
        try:
            # Validate parameters
            self._validate_parameters(kwargs)
            
            # Execute the tool
            result = await self.execute(**kwargs)
            
            # Update statistics
            execution_time = time.time() - start_time
            self.execution_count += 1
            self.total_execution_time += execution_time
            
            return result
            
        except Exception as e:
            self.error_count += 1
            execution_time = time.time() - start_time
            
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=execution_time,
                timestamp=datetime.now(),
                metadata={
                    'error_type': type(e).__name__,
                    'parameters': kwargs
                }
            )
    
    def _validate_parameters(self, parameters: Dict[str, Any]) -> None:
        """Validate tool parameters"""
        schema = self.get_schema()
        required_params = schema.get('required', [])
        
        for param in required_params:
            if param not in parameters:
                raise ToolExecutionError(f"Missing required parameter: {param}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get tool execution statistics"""
        avg_execution_time = (
            self.total_execution_time / self.execution_count 
            if self.execution_count > 0 else 0
        )
        
        return {
            'name': self.name,
            'execution_count': self.execution_count,
            'error_count': self.error_count,
            'success_rate': (self.execution_count - self.error_count) / max(self.execution_count, 1),
            'total_execution_time': self.total_execution_time,
            'average_execution_time': avg_execution_time
        }
    
    def reset_stats(self) -> None:
        """Reset tool statistics"""
        self.execution_count = 0
        self.total_execution_time = 0.0
        self.error_count = 0


class ToolRegistry:
    """Registry for managing tools"""
    
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        self._categories: Dict[str, List[str]] = {}
    
    def register(self, tool: BaseTool, category: str = "general") -> None:
        """Register a tool"""
        self._tools[tool.name] = tool
        
        if category not in self._categories:
            self._categories[category] = []
        self._categories[category].append(tool.name)
    
    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name"""
        return self._tools.get(name)
    
    def get_tools_by_category(self, category: str) -> List[BaseTool]:
        """Get all tools in a category"""
        tool_names = self._categories.get(category, [])
        return [self._tools[name] for name in tool_names if name in self._tools]
    
    def list_tools(self) -> List[str]:
        """List all registered tool names"""
        return list(self._tools.keys())
    
    def list_categories(self) -> List[str]:
        """List all tool categories"""
        return list(self._categories.keys())
    
    def get_all_schemas(self) -> Dict[str, Dict[str, Any]]:
        """Get all tool schemas"""
        schemas = {}
        for name, tool in self._tools.items():
            schemas[name] = tool.get_schema()
        return schemas
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all tools"""
        stats = {}
        for name, tool in self._tools.items():
            stats[name] = tool.get_stats()
        return stats
    
    def reset_all_stats(self) -> None:
        """Reset statistics for all tools"""
        for tool in self._tools.values():
            tool.reset_stats()


class ToolExecutor:
    """Tool executor with retry and timeout logic"""
    
    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.max_retries = settings.max_retry_attempts
        self.timeout_seconds = settings.timeout_seconds
    
    async def execute_tool(self, 
                          tool_name: str, 
                          parameters: Dict[str, Any],
                          timeout: Optional[int] = None,
                          max_retries: Optional[int] = None) -> ToolResult:
        """Execute a tool with retry and timeout"""
        tool = self.registry.get_tool(tool_name)
        if not tool:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error_message=f"Tool '{tool_name}' not found",
                execution_time=0.0,
                timestamp=datetime.now()
            )
        
        timeout = timeout or self.timeout_seconds
        max_retries = max_retries or self.max_retries
        
        last_result = None
        
        for attempt in range(max_retries + 1):
            try:
                # Execute with timeout
                result = await asyncio.wait_for(
                    tool.safe_execute(**parameters),
                    timeout=timeout
                )
                
                if result.success:
                    return result
                else:
                    last_result = result
                    if attempt < max_retries:
                        await asyncio.sleep(0.5 * (attempt + 1))  # Exponential backoff
                    
            except asyncio.TimeoutError:
                last_result = ToolResult(
                    tool_name=tool_name,
                    success=False,
                    error_message=f"Tool execution timed out after {timeout} seconds",
                    execution_time=timeout,
                    timestamp=datetime.now()
                )
                if attempt < max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
            
            except Exception as e:
                last_result = ToolResult(
                    tool_name=tool_name,
                    success=False,
                    error_message=str(e),
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
                if attempt < max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
        
        # All retries failed
        if last_result:
            last_result.metadata['retry_attempts'] = max_retries
            return last_result
        else:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error_message="Tool execution failed after all retries",
                execution_time=0.0,
                timestamp=datetime.now(),
                metadata={'retry_attempts': max_retries}
            )
    
    async def execute_parallel_tools(self, 
                                    tool_calls: List[Dict[str, Any]]) -> List[ToolResult]:
        """Execute multiple tools in parallel"""
        tasks = []
        
        for tool_call in tool_calls:
            task = self.execute_tool(
                tool_name=tool_call['tool_name'],
                parameters=tool_call.get('parameters', {}),
                timeout=tool_call.get('timeout'),
                max_retries=tool_call.get('max_retries')
            )
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to ToolResult
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(ToolResult(
                    tool_name=tool_calls[i]['tool_name'],
                    success=False,
                    error_message=str(result),
                    execution_time=0.0,
                    timestamp=datetime.now()
                ))
            else:
                processed_results.append(result)
        
        return processed_results


# Global tool registry instance
tool_registry = ToolRegistry()
tool_executor = ToolExecutor(tool_registry)
