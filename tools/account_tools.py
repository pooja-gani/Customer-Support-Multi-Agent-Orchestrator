"""
Account tools for Customer Support Squad
"""

import uuid
import random
from typing import Dict, Any, Optional
from datetime import datetime, timedelta

from core.exceptions import ToolExecutionError
from schemas.tool_schemas import (
    PasswordResetRequest, EmailUpdateRequest, AccountOperationResult, ToolResult
)
from tools.base_tools import BaseTool
from tools.mock_databases import MockAccountDB


class ResetPasswordTool(BaseTool):
    """Tool to reset user password"""
    
    def __init__(self):
        super().__init__(
            name="reset_password",
            description="Reset user password with verification"
        )
        self.db = MockAccountDB()
    
    async def execute(self, 
                     user_id: str,
                     email: str,
                     reset_method: str = "email",
                     verification_code: Optional[str] = None) -> ToolResult:
        """Execute the reset password tool"""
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
            
            # Verify email
            if user.email.lower() != email.lower():
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Email does not match user record",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Check security
            security_check = self.db.check_user_security(user_id, email)
            if not security_check["valid"]:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message=security_check.get("reason", "Security check failed"),
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Handle verification
            if verification_code:
                # Verify the code
                reset_id = f"reset_{user_id}"  # Simplified for demo
                if not self.db.verify_password_reset(reset_id, verification_code):
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        error_message="Invalid or expired verification code",
                        execution_time=0.0,
                        timestamp=datetime.now()
                    )
                
                # Password reset successful
                result = AccountOperationResult(
                    success=True,
                    operation_type="password_reset",
                    user_id=user_id,
                    result_message="Password has been successfully reset",
                    requires_follow_up=True,
                    follow_up_actions=["User should change password on next login", "Monitor account for suspicious activity"],
                    security_notes=["Password reset completed via email verification"]
                )
                
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result_data=result.dict(),
                    execution_time=0.0,
                    timestamp=datetime.now(),
                    metadata={
                        "reset_method": reset_method,
                        "security_flags": security_check.get("security_flags", [])
                    }
                )
            
            else:
                # Generate and send verification code
                verification_code = self.db.create_password_reset_request(user_id, email)
                
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result_data={
                        "user_id": user_id,
                        "email": email,
                        "verification_code": verification_code,
                        "reset_method": reset_method,
                        "message": "Verification code sent to email",
                        "expires_in_hours": 1
                    },
                    execution_time=0.0,
                    timestamp=datetime.now(),
                    metadata={
                        "requires_verification": True,
                        "verification_method": reset_method,
                        "security_flags": security_check.get("security_flags", [])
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
                        "user_id": {
                            "type": "string",
                            "description": "The user ID requesting password reset"
                        },
                        "email": {
                            "type": "string",
                            "description": "The email address for verification"
                        },
                        "reset_method": {
                            "type": "string",
                            "description": "Method for password reset",
                            "enum": ["email", "sms", "security_question", "admin"]
                        },
                        "verification_code": {
                            "type": "string",
                            "description": "Optional verification code if already received"
                        }
                    },
                    "required": ["user_id", "email"]
                }
            }
        }


class UpdateEmailTool(BaseTool):
    """Tool to update user email"""
    
    def __init__(self):
        super().__init__(
            name="update_email",
            description="Update user email address with verification"
        )
        self.db = MockAccountDB()
    
    async def execute(self,
                     user_id: str,
                     current_email: str,
                     new_email: str,
                     verification_code: Optional[str] = None) -> ToolResult:
        """Execute the update email tool"""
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
            
            # Verify current email
            if user.email.lower() != current_email.lower():
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Current email does not match user record",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Check if new email is already taken
            existing_user = self.db.get_user_by_email(new_email)
            if existing_user and existing_user.user_id != user_id:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="New email address is already in use",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Handle verification
            if verification_code:
                # Verify the code
                update_id = f"update_{user_id}"  # Simplified for demo
                if not self.db.verify_email_update(update_id, verification_code):
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        error_message="Invalid or expired verification code",
                        execution_time=0.0,
                        timestamp=datetime.now()
                    )
                
                # Email update successful
                result = AccountOperationResult(
                    success=True,
                    operation_type="email_update",
                    user_id=user_id,
                    result_message=f"Email successfully updated from {current_email} to {new_email}",
                    requires_follow_up=True,
                    follow_up_actions=["User must verify new email address", "Update notification preferences"],
                    security_notes=["Email change completed with verification", "Previous email notified of change"]
                )
                
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result_data=result.dict(),
                    execution_time=0.0,
                    timestamp=datetime.now(),
                    metadata={
                        "old_email": current_email,
                        "new_email": new_email,
                        "verification_required": False
                    }
                )
            
            else:
                # Generate and send verification code
                verification_code = self.db.create_email_update_request(user_id, current_email, new_email)
                
                return ToolResult(
                    tool_name=self.name,
                    success=True,
                    result_data={
                        "user_id": user_id,
                        "current_email": current_email,
                        "new_email": new_email,
                        "verification_code": verification_code,
                        "message": "Verification code sent to current email",
                        "expires_in_hours": 24
                    },
                    execution_time=0.0,
                    timestamp=datetime.now(),
                    metadata={
                        "requires_verification": True,
                        "verification_method": "email"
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
                        "user_id": {
                            "type": "string",
                            "description": "The user ID requesting email update"
                        },
                        "current_email": {
                            "type": "string",
                            "description": "The current email address"
                        },
                        "new_email": {
                            "type": "string",
                            "description": "The new email address"
                        },
                        "verification_code": {
                            "type": "string",
                            "description": "Optional verification code if already received"
                        }
                    },
                    "required": ["user_id", "current_email", "new_email"]
                }
            }
        }


class GetAccountInfoTool(BaseTool):
    """Tool to get account information"""
    
    def __init__(self):
        super().__init__(
            name="get_account_info",
            description="Get detailed account information for a user"
        )
        self.db = MockAccountDB()
    
    async def execute(self, user_id: str) -> ToolResult:
        """Execute the get account info tool"""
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
            
            # Check security
            security_check = self.db.check_user_security(user_id, user.email)
            
            # Compile account info
            account_info = {
                "user_id": user.user_id,
                "name": user.name,
                "email": user.email,
                "phone": user.phone,
                "created_at": user.created_at.isoformat(),
                "last_login": user.last_login.isoformat() if user.last_login else None,
                "is_active": user.is_active,
                "email_verified": user.email_verified,
                "security_flags": security_check.get("security_flags", []),
                "account_age_days": (datetime.now() - user.created_at).days
            }
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=account_info,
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
                            "description": "The user ID to get account info for"
                        }
                    },
                    "required": ["user_id"]
                }
            }
        }


class VerifyEmailTool(BaseTool):
    """Tool to verify email address"""
    
    def __init__(self):
        super().__init__(
            name="verify_email",
            description="Verify user email address"
        )
        self.db = MockAccountDB()
    
    async def execute(self, user_id: str, email: str) -> ToolResult:
        """Execute the verify email tool"""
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
            
            # Verify email matches
            if user.email.lower() != email.lower():
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Email does not match user record",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Mark email as verified
            user.email_verified = True
            
            result = AccountOperationResult(
                success=True,
                operation_type="email_verification",
                user_id=user_id,
                result_message="Email address successfully verified",
                requires_follow_up=False,
                security_notes=["Email verification completed"]
            )
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=result.dict(),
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
                            "description": "The user ID to verify email for"
                        },
                        "email": {
                            "type": "string",
                            "description": "The email address to verify"
                        }
                    },
                    "required": ["user_id", "email"]
                }
            }
        }


class DeactivateAccountTool(BaseTool):
    """Tool to deactivate user account"""
    
    def __init__(self):
        super().__init__(
            name="deactivate_account",
            description="Deactivate user account (admin function)"
        )
        self.db = MockAccountDB()
    
    async def execute(self, user_id: str, reason: str, admin_user_id: str) -> ToolResult:
        """Execute the deactivate account tool"""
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
            
            # Check if already deactivated
            if not user.is_active:
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error_message="Account is already deactivated",
                    execution_time=0.0,
                    timestamp=datetime.now()
                )
            
            # Deactivate account
            user.is_active = False
            
            result = AccountOperationResult(
                success=True,
                operation_type="account_deactivation",
                user_id=user_id,
                result_message=f"Account deactivated by admin {admin_user_id}",
                requires_follow_up=True,
                follow_up_actions=["Notify user of deactivation", "Backup user data", "Handle active subscriptions"],
                security_notes=[f"Account deactivated by {admin_user_id}", f"Reason: {reason}"]
            )
            
            return ToolResult(
                tool_name=self.name,
                success=True,
                result_data=result.dict(),
                execution_time=0.0,
                timestamp=datetime.now(),
                metadata={
                    "admin_user_id": admin_user_id,
                    "deactivation_reason": reason,
                    "deactivated_at": datetime.now().isoformat()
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
                        "user_id": {
                            "type": "string",
                            "description": "The user ID to deactivate"
                        },
                        "reason": {
                            "type": "string",
                            "description": "Reason for deactivation"
                        },
                        "admin_user_id": {
                            "type": "string",
                            "description": "The admin user ID performing deactivation"
                        }
                    },
                    "required": ["user_id", "reason", "admin_user_id"]
                }
            }
        }


class AccountTools:
    """Collection of account tools"""
    
    def __init__(self):
        self.tools = {
            "reset_password": ResetPasswordTool(),
            "update_email": UpdateEmailTool(),
            "get_account_info": GetAccountInfoTool(),
            "verify_email": VerifyEmailTool(),
            "deactivate_account": DeactivateAccountTool()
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
