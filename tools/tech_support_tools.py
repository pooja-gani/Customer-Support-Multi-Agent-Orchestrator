"""
Tech support tools for Customer Support Squad
"""

import uuid
import random
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta

from core.exceptions import ToolExecutionError
from schemas.tool_schemas import TechSupportQuery, TechSupportResult, ToolResult
from tools.base_tools import BaseTool
from tools.mock_databases import MockTechSupportDB


class CreateTicketTool(BaseTool):
    """Tool to create support ticket"""
    
    def __init__(self):
        super().__init__(
            name="create_support_ticket",
            description="Create a new support ticket"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self, 
                     user_id: str,
                     subject: str,
                     category: str,
                     description: str,
                     priority: str = "medium") -> ToolResult:
        """Execute the create ticket tool"""
        try:
            # Validate category
            valid_categories = ["installation", "troubleshooting", "performance", "feature", "bug", "general"]
            if category not in valid_categories:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Invalid category. Must be one of: {valid_categories}",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Validate priority
            valid_priorities = ["low", "medium", "high", "urgent"]
            if priority not in valid_priorities:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Invalid priority. Must be one of: {valid_priorities}",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Create ticket
            ticket_id = self.db.create_ticket(user_id, subject, category, description)
            
            # Get created ticket
            ticket = self.db.get_ticket(ticket_id)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "ticket_id": ticket_id,
                    "user_id": user_id,
                    "subject": subject,
                    "category": category,
                    "priority": priority,
                    "status": ticket["status"],
                    "created_at": ticket["created_at"].isoformat(),
                    "message": "Support ticket created successfully"
                },
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {
                            "type": "string",
                            "description": "The user ID creating the ticket"
                        },
                        "subject": {
                            "type": "string",
                            "description": "The ticket subject"
                        },
                        "category": {
                            "type": "string",
                            "description": "The ticket category",
                            "enum": ["installation", "troubleshooting", "performance", "feature", "bug", "general"]
                        },
                        "description": {
                            "type": "string",
                            "description": "Detailed description of the issue"
                        },
                        "priority": {
                            "type": "string",
                            "description": "Ticket priority",
                            "enum": ["low", "medium", "high", "urgent"]
                        }
                    },
                    "required": ["user_id", "subject", "category", "description"]
                }
            }
        }


class GetTicketTool(BaseTool):
    """Tool to get support ticket information"""
    
    def __init__(self):
        super().__init__(
            name="get_support_ticket",
            description="Get support ticket information by ticket ID"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self, ticket_id: str, user_id: Optional[str] = None) -> ToolResult:
        """Execute the get ticket tool"""
        try:
            # Get ticket
            ticket = self.db.get_ticket(ticket_id)
            if not ticket:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Ticket {ticket_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Verify user ID if provided
            if user_id and ticket["user_id"] != user_id:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Ticket does not belong to the specified user",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Format ticket data
            ticket_data = {
                "ticket_id": ticket["ticket_id"],
                "user_id": ticket["user_id"],
                "subject": ticket["subject"],
                "category": ticket["category"],
                "status": ticket["status"],
                "priority": ticket["priority"],
                "description": ticket["description"],
                "resolution": ticket["resolution"],
                "created_at": ticket["created_at"].isoformat(),
                "updated_at": ticket["updated_at"].isoformat()
            }
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=ticket_data,
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_id": {
                            "type": "string",
                            "description": "The ticket ID to retrieve"
                        },
                        "user_id": {
                            "type": "string",
                            "description": "Optional user ID for verification"
                        }
                    },
                    "required": ["ticket_id"]
                }
            }
        }


class GetUserTicketsTool(BaseTool):
    """Tool to get all tickets for a user"""
    
    def __init__(self):
        super().__init__(
            name="get_user_tickets",
            description="Get all support tickets for a user"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self, user_id: str, status: Optional[str] = None) -> ToolResult:
        """Execute the get user tickets tool"""
        try:
            # Get user tickets
            tickets = self.db.get_user_tickets(user_id)
            
            # Filter by status if specified
            if status:
                tickets = [ticket for ticket in tickets if ticket["status"] == status]
            
            # Format tickets
            ticket_list = []
            for ticket in tickets:
                ticket_data = {
                    "ticket_id": ticket["ticket_id"],
                    "subject": ticket["subject"],
                    "category": ticket["category"],
                    "status": ticket["status"],
                    "priority": ticket["priority"],
                    "created_at": ticket["created_at"].isoformat(),
                    "updated_at": ticket["updated_at"].isoformat()
                }
                ticket_list.append(ticket_data)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "user_id": user_id,
                    "total_tickets": len(ticket_list),
                    "tickets": ticket_list
                },
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "user_id": {
                            "type": "string",
                            "description": "The user ID to get tickets for"
                        },
                        "status": {
                            "type": "string",
                            "description": "Optional status filter (open, in_progress, resolved, closed)"
                        }
                    },
                    "required": ["user_id"]
                }
            }
        }


class UpdateTicketTool(BaseTool):
    """Tool to update support ticket"""
    
    def __init__(self):
        super().__init__(
            name="update_support_ticket",
            description="Update support ticket status and resolution"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self,
                     ticket_id: str,
                     status: str,
                     resolution: Optional[str] = None,
                     user_id: Optional[str] = None) -> ToolResult:
        """Execute the update ticket tool"""
        try:
            # Validate status
            valid_statuses = ["open", "in_progress", "resolved", "closed"]
            if status not in valid_statuses:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Invalid status. Must be one of: {valid_statuses}",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Get ticket
            ticket = self.db.get_ticket(ticket_id)
            if not ticket:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Ticket {ticket_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Verify user ID if provided
            if user_id and ticket["user_id"] != user_id:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Ticket does not belong to the specified user",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Update ticket
            success = self.db.update_ticket_status(ticket_id, status, resolution)
            if not success:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Failed to update ticket",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Get updated ticket
            updated_ticket = self.db.get_ticket(ticket_id)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "ticket_id": ticket_id,
                    "old_status": ticket["status"],
                    "new_status": status,
                    "resolution": resolution,
                    "updated_at": updated_ticket["updated_at"].isoformat(),
                    "message": "Ticket updated successfully"
                },
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticket_id": {
                            "type": "string",
                            "description": "The ticket ID to update"
                        },
                        "status": {
                            "type": "string",
                            "description": "New ticket status",
                            "enum": ["open", "in_progress", "resolved", "closed"]
                        },
                        "resolution": {
                            "type": "string",
                            "description": "Optional resolution description"
                        },
                        "user_id": {
                            "type": "string",
                            "description": "Optional user ID for verification"
                        }
                    },
                    "required": ["ticket_id", "status"]
                }
            }
        }


class SearchKnowledgeBaseTool(BaseTool):
    """Tool to search knowledge base"""
    
    def __init__(self):
        super().__init__(
            name="search_knowledge_base",
            description="Search the knowledge base for articles"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self, 
                     query: str,
                     category: Optional[str] = None,
                     max_results: int = 5) -> ToolResult:
        """Execute the search knowledge base tool"""
        try:
            # Validate max_results
            if max_results <= 0 or max_results > 20:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="max_results must be between 1 and 20",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Search knowledge base
            articles = self.db.search_knowledge_base(query, category)
            
            # Limit results
            articles = articles[:max_results]
            
            # Format articles
            article_list = []
            for article in articles:
                article_data = {
                    "kb_id": article["kb_id"],
                    "title": article["title"],
                    "category": article["category"],
                    "content": article["content"][:500] + "..." if len(article["content"]) > 500 else article["content"],
                    "views": article["views"],
                    "helpful_votes": article["helpful_votes"],
                    "created_at": article["created_at"].isoformat(),
                    "updated_at": article["updated_at"].isoformat()
                }
                article_list.append(article_data)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "query": query,
                    "category": category,
                    "total_found": len(article_list),
                    "articles": article_list
                },
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        },
                        "category": {
                            "type": "string",
                            "description": "Optional category filter"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return (1-20)"
                        }
                    },
                    "required": ["query"]
                }
            }
        }


class GetProductVersionTool(BaseTool):
    """Tool to get product version information"""
    
    def __init__(self):
        super().__init__(
            name="get_product_version",
            description="Get product version information"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self, version: Optional[str] = None) -> ToolResult:
        """Execute the get product version tool"""
        try:
            if version:
                # Get specific version
                version_info = self.db.get_version_info(version)
                if not version_info:
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        error_message=f"Version {version} not found",
                        execution_time=0.0,
                        timestamp=datetime.now()
                    )
                
                version_data = [version_info]
            else:
                # Get latest version
                latest = self.db.get_latest_version()
                if latest:
                    version_data = [latest]
                else:
                    version_data = []
            
            # Format version data
            formatted_versions = []
            for ver in version_data:
                version_info = {
                    "version": ver["version"],
                    "description": ver["description"],
                    "release_date": ver["release_date"].isoformat(),
                    "is_latest": ver["is_latest"],
                    "download_url": ver["download_url"],
                    "changelog": ver["changelog"][:200] + "..." if len(ver["changelog"]) > 200 else ver["changelog"]
                }
                formatted_versions.append(version_info)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "versions": formatted_versions,
                    "query_version": version
                },
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "version": {
                            "type": "string",
                            "description": "Optional specific version to retrieve"
                        }
                    }
                }
            }
        }


class GetAllVersionsTool(BaseTool):
    """Tool to get all product versions"""
    
    def __init__(self):
        super().__init__(
            name="get_all_product_versions",
            description="Get all available product versions"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self) -> ToolResult:
        """Execute the get all versions tool"""
        try:
            # Get all versions
            versions = self.db.get_all_versions()
            
            # Format versions
            version_list = []
            for ver in versions:
                version_info = {
                    "version": ver["version"],
                    "description": ver["description"],
                    "release_date": ver["release_date"].isoformat(),
                    "is_latest": ver["is_latest"],
                    "download_url": ver["download_url"]
                }
                version_list.append(version_info)
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "total_versions": len(version_list),
                    "versions": version_list
                },
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }


class GetSupportStatsTool(BaseTool):
    """Tool to get support statistics"""
    
    def __init__(self):
        super().__init__(
            name="get_support_statistics",
            description="Get support ticket statistics"
        )
        self.db = MockTechSupportDB()
    
    async def execute(self) -> ToolResult:
        """Execute the get support stats tool"""
        try:
            # Get statistics
            stats = self.db.get_ticket_statistics()
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=stats,
                execution_time=0.0,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            return ToolResult(
                tool_name=self.name,
                success=False,
                error_message=str(e),
                execution_time=0.0,
                timestamp=datetime.now()
            )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }
        }


class TechSupportTools:
    """Collection of tech support tools"""
    
    def __init__(self):
        self.tools = {
            "create_support_ticket": CreateTicketTool(),
            "get_support_ticket": GetTicketTool(),
            "get_user_tickets": GetUserTicketsTool(),
            "update_support_ticket": UpdateTicketTool(),
            "search_knowledge_base": SearchKnowledgeBaseTool(),
            "get_product_version": GetProductVersionTool(),
            "get_all_product_versions": GetAllVersionsTool(),
            "get_support_statistics": GetSupportStatsTool()
        }
    
    def get_tool(self, tool_name: str) -> Optional[BaseTool]:
        """Get a specific tool"""
        return self.tools.get(tool_name)
    
    def get_all_tools(self) -> Dict[str, BaseTool]:
        """Get all tools"""
        return self.tools.copy()
    
    def get_tool_names(self) -> list:
        """Get all tool names"""
        return list(self.tools.keys())
