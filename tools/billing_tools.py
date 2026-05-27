"""
Billing tools for Customer Support Squad
"""

import uuid
from typing import Dict, Any, Optional
from datetime import datetime, timedelta

from core.exceptions import ToolExecutionError
from schemas.tool_schemas import (
    InvoiceInfo, RefundRequest, RefundResult, ToolResult
)
from tools.base_tools import BaseTool
from tools.mock_databases import MockBillingDB


class GetInvoiceTool(BaseTool):
    """Tool to get invoice information"""
    
    def __init__(self):
        super().__init__(
            name="get_invoice",
            description="Get invoice information by invoice ID or user ID"
        )
        self.db = MockBillingDB()
    
    async def execute(self, invoice_id: str, user_id: Optional[str] = None) -> ToolResult:
        """Execute the get invoice tool"""
        try:
            # Get invoice
            invoice = self.db.get_invoice(invoice_id)
            
            if not invoice:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Invoice {invoice_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Verify user ID if provided
            if user_id and invoice.user_id != user_id:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Invoice does not belong to the specified user",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Convert to InvoiceInfo schema
            invoice_info = InvoiceInfo(
                invoice_id=invoice.invoice_id,
                user_id=invoice.user_id,
                amount=invoice.amount,
                currency=invoice.currency,
                issue_date=invoice.issue_date.date(),
                due_date=invoice.due_date.date(),
                status=invoice.status,
                items=invoice.items,
                payment_method=invoice.payment_method,
                refund_eligible=invoice.refund_deadline and datetime.now() < invoice.refund_deadline,
                refund_deadline=invoice.refund_deadline.date() if invoice.refund_deadline else None
            )
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=invoice_info.dict(),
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
                        "invoice_id": {
                            "type": "string",
                            "description": "The invoice ID to retrieve"
                        },
                        "user_id": {
                            "type": "string",
                            "description": "Optional user ID for verification"
                        }
                    },
                    "required": ["invoice_id"]
                }
            }
        }


class GetUserInvoicesTool(BaseTool):
    """Tool to get all invoices for a user"""
    
    def __init__(self):
        super().__init__(
            name="get_user_invoices",
            description="Get all invoices for a specific user"
        )
        self.db = MockBillingDB()
    
    async def execute(self, user_id: str, status: Optional[str] = None) -> ToolResult:
        """Execute the get user invoices tool"""
        try:
            # Get user
            user = self.db.get_user(user_id)
            if not user:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"User {user_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Get user invoices
            invoices = self.db.get_user_invoices(user_id)
            
            # Filter by status if specified
            if status:
                invoices = [inv for inv in invoices if inv.status == status]
            
            # Convert to InvoiceInfo schemas
            invoice_list = []
            for invoice in invoices:
                invoice_info = InvoiceInfo(
                    invoice_id=invoice.invoice_id,
                    user_id=invoice.user_id,
                    amount=invoice.amount,
                    currency=invoice.currency,
                    issue_date=invoice.issue_date.date(),
                    due_date=invoice.due_date.date(),
                    status=invoice.status,
                    items=invoice.items,
                    payment_method=invoice.payment_method,
                    refund_eligible=invoice.refund_deadline and datetime.now() < invoice.refund_deadline,
                    refund_deadline=invoice.refund_deadline.date() if invoice.refund_deadline else None
                )
                invoice_list.append(invoice_info.dict())
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "user_id": user_id,
                    "user_name": user.name,
                    "user_email": user.email,
                    "total_invoices": len(invoice_list),
                    "invoices": invoice_list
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
                            "description": "The user ID to get invoices for"
                        },
                        "status": {
                            "type": "string",
                            "description": "Optional status filter (paid, pending, overdue, cancelled, refunded)"
                        }
                    },
                    "required": ["user_id"]
                }
            }
        }


class ProcessRefundTool(BaseTool):
    """Tool to process refund requests"""
    
    def __init__(self):
        super().__init__(
            name="process_refund",
            description="Process a refund request for an invoice"
        )
        self.db = MockBillingDB()
    
    async def execute(self, 
                     invoice_id: str,
                     user_id: str,
                     amount: float,
                     reason: str,
                     refund_type: str = "full") -> ToolResult:
        """Execute the process refund tool"""
        try:
            # Validate input
            if amount <= 0:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Refund amount must be positive",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Get invoice
            invoice = self.db.get_invoice(invoice_id)
            if not invoice:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Invoice {invoice_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Verify user
            if invoice.user_id != user_id:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Invoice does not belong to the specified user",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Check refund eligibility
            eligibility = self.db.check_refund_eligibility(invoice_id, amount)
            if not eligibility["eligible"]:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=eligibility["reason"],
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Create refund request
            refund = self.db.create_refund(invoice_id, user_id, amount, reason)
            
            # Determine if approval is needed
            requires_approval = amount > 1000.0  # Threshold for approval
            
            # Auto-approve for small amounts
            if not requires_approval:
                self.db.update_refund_status(refund.refund_id, "approved", "system")
                self.db.update_refund_status(refund.refund_id, "processed", "system")
                self.db.update_refund_status(refund.refund_id, "completed", "system")
                refund.status = "completed"
                refund.approved_by = "system"
                refund.processing_date = datetime.now()
                refund.completion_date = datetime.now()
            
            # Create result
            refund_result = RefundResult(
                success=True,
                refund_id=refund.refund_id,
                amount=refund.amount,
                status=refund.status,
                processing_time=1 if refund.status == "completed" else None,
                approval_required=requires_approval
            )
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=refund_result.dict(),
                execution_time=0.0,
                timestamp=datetime.now(),
                metadata={
                    "requires_approval": requires_approval,
                    "approval_threshold": 1000.0,
                    "max_refund_amount": eligibility.get("max_refund_amount", amount)
                }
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
                        "invoice_id": {
                            "type": "string",
                            "description": "The invoice ID to refund"
                        },
                        "user_id": {
                            "type": "string",
                            "description": "The user ID requesting the refund"
                        },
                        "amount": {
                            "type": "number",
                            "description": "The refund amount"
                        },
                        "reason": {
                            "type": "string",
                            "description": "The reason for the refund"
                        },
                        "refund_type": {
                            "type": "string",
                            "description": "Type of refund (full or partial)",
                            "enum": ["full", "partial"]
                        }
                    },
                    "required": ["invoice_id", "user_id", "amount", "reason"]
                }
            }
        }


class GetRefundStatusTool(BaseTool):
    """Tool to get refund status"""
    
    def __init__(self):
        super().__init__(
            name="get_refund_status",
            description="Get the status of a refund request"
        )
        self.db = MockBillingDB()
    
    async def execute(self, refund_id: str, user_id: Optional[str] = None) -> ToolResult:
        """Execute the get refund status tool"""
        try:
            # Get refund
            refund = self.db.get_refund(refund_id)
            if not refund:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"Refund {refund_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Verify user ID if provided
            if user_id and refund.user_id != user_id:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Refund does not belong to the specified user",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Get invoice info for context
            invoice = self.db.get_invoice(refund.invoice_id)
            
            # Calculate processing time
            processing_time = None
            if refund.processing_date and refund.request_date:
                processing_time = (refund.processing_date - refund.request_date).days
            
            result_data = {
                "refund_id": refund.refund_id,
                "invoice_id": refund.invoice_id,
                "user_id": refund.user_id,
                "amount": refund.amount,
                "reason": refund.reason,
                "status": refund.status,
                "request_date": refund.request_date.isoformat(),
                "processing_date": refund.processing_date.isoformat() if refund.processing_date else None,
                "completion_date": refund.completion_date.isoformat() if refund.completion_date else None,
                "approved_by": refund.approved_by,
                "processing_time_days": processing_time,
                "invoice_amount": invoice.amount if invoice else None,
                "invoice_status": invoice.status if invoice else None
            }
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=result_data,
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
                        "refund_id": {
                            "type": "string",
                            "description": "The refund ID to check"
                        },
                        "user_id": {
                            "type": "string",
                            "description": "Optional user ID for verification"
                        }
                    },
                    "required": ["refund_id"]
                }
            }
        }


class GetUserRefundsTool(BaseTool):
    """Tool to get all refunds for a user"""
    
    def __init__(self):
        super().__init__(
            name="get_user_refunds",
            description="Get all refund requests for a specific user"
        )
        self.db = MockBillingDB()
    
    async def execute(self, user_id: str, status: Optional[str] = None) -> ToolResult:
        """Execute the get user refunds tool"""
        try:
            # Get user
            user = self.db.get_user(user_id)
            if not user:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=f"User {user_id} not found",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Get user refunds
            refunds = self.db.get_user_refunds(user_id)
            
            # Filter by status if specified
            if status:
                refunds = [ref for ref in refunds if ref.status == status]
            
            # Convert to result format
            refund_list = []
            total_refunded = 0.0
            
            for refund in refunds:
                # Calculate processing time
                processing_time = None
                if refund.processing_date and refund.request_date:
                    processing_time = (refund.processing_date - refund.request_date).days
                
                refund_data = {
                    "refund_id": refund.refund_id,
                    "invoice_id": refund.invoice_id,
                    "amount": refund.amount,
                    "reason": refund.reason,
                    "status": refund.status,
                    "request_date": refund.request_date.isoformat(),
                    "processing_date": refund.processing_date.isoformat() if refund.processing_date else None,
                    "completion_date": refund.completion_date.isoformat() if refund.completion_date else None,
                    "approved_by": refund.approved_by,
                    "processing_time_days": processing_time
                }
                refund_list.append(refund_data)
                
                # Add to total if completed
                if refund.status in ["approved", "processed", "completed"]:
                    total_refunded += refund.amount
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data={
                    "user_id": user_id,
                    "user_name": user.name,
                    "user_email": user.email,
                    "total_refunds": len(refund_list),
                    "total_amount_refunded": total_refunded,
                    "refunds": refund_list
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
                            "description": "The user ID to get refunds for"
                        },
                        "status": {
                            "type": "string",
                            "description": "Optional status filter (requested, approved, pending, processed, completed, rejected, cancelled)"
                        }
                    },
                    "required": ["user_id"]
                }
            }
        }


class BillingTools:
    """Collection of billing tools"""
    
    def __init__(self):
        self.tools = {
            "get_invoice": GetInvoiceTool(),
            "get_user_invoices": GetUserInvoicesTool(),
            "process_refund": ProcessRefundTool(),
            "get_refund_status": GetRefundStatusTool(),
            "get_user_refunds": GetUserRefundsTool()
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
