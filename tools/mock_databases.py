"""
Mock databases for Customer Support Squad tools
"""

import uuid
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import random

from schemas.tool_schemas import InvoiceInfo, RefundResult, AccountOperationResult


@dataclass
class UserRecord:
    """User record for mock database"""
    user_id: str
    email: str
    name: str
    phone: Optional[str] = None
    created_at: datetime = None
    last_login: Optional[datetime] = None
    is_active: bool = True
    security_questions: List[str] = None
    email_verified: bool = True
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.security_questions is None:
            self.security_questions = [
                "What was your first pet's name?",
                "What city were you born in?",
                "What is your mother's maiden name?"
            ]


@dataclass
class InvoiceRecord:
    """Invoice record for mock database"""
    invoice_id: str
    user_id: str
    amount: float
    currency: str = "USD"
    issue_date: datetime = None
    due_date: datetime = None
    status: str = "paid"
    items: List[Dict[str, Any]] = None
    payment_method: Optional[str] = None
    refund_deadline: Optional[datetime] = None
    
    def __post_init__(self):
        if self.issue_date is None:
            self.issue_date = datetime.now() - timedelta(days=random.randint(1, 365))
        if self.due_date is None:
            self.due_date = self.issue_date + timedelta(days=30)
        if self.items is None:
            self.items = [
                {"name": "Product License", "quantity": 1, "price": self.amount},
                {"name": "Support Package", "quantity": 1, "price": 0.0}
            ]
        if self.refund_deadline is None:
            self.refund_deadline = self.issue_date + timedelta(days=90)


@dataclass
class RefundRecord:
    """Refund record for mock database"""
    refund_id: str
    invoice_id: str
    user_id: str
    amount: float
    reason: str
    status: str = "requested"
    request_date: datetime = None
    processing_date: Optional[datetime] = None
    completion_date: Optional[datetime] = None
    approved_by: Optional[str] = None
    
    def __post_init__(self):
        if self.request_date is None:
            self.request_date = datetime.now()


class MockBillingDB:
    """Mock billing database"""
    
    def __init__(self):
        self.users: Dict[str, UserRecord] = {}
        self.invoices: Dict[str, InvoiceRecord] = {}
        self.refunds: Dict[str, RefundRecord] = {}
        self._initialize_sample_data()
    
    def _initialize_sample_data(self) -> None:
        """Initialize sample data"""
        # Sample users
        users_data = [
            ("user001", "john.doe@example.com", "John Doe", "+1-555-0101"),
            ("user002", "jane.smith@example.com", "Jane Smith", "+1-555-0102"),
            ("user003", "bob.wilson@example.com", "Bob Wilson", "+1-555-0103"),
            ("user004", "alice.brown@example.com", "Alice Brown", "+1-555-0104"),
            ("user005", "charlie.davis@example.com", "Charlie Davis", "+1-555-0105"),
        ]
        
        for user_id, email, name, phone in users_data:
            self.users[user_id] = UserRecord(
                user_id=user_id,
                email=email,
                name=name,
                phone=phone
            )
        
        # Sample invoices
        invoice_data = [
            ("INV001", "user001", 299.99, "paid"),
            ("INV002", "user001", 149.99, "paid"),
            ("INV003", "user002", 599.99, "paid"),
            ("INV004", "user003", 199.99, "pending"),
            ("INV005", "user004", 399.99, "paid"),
            ("INV006", "user005", 799.99, "overdue"),
            ("INV007", "user002", 99.99, "paid"),
            ("INV008", "user003", 499.99, "paid"),
            ("INV009", "user001", 199.99, "paid"),
            ("INV010", "user004", 299.99, "cancelled"),
        ]
        
        for invoice_id, user_id, amount, status in invoice_data:
            self.invoices[invoice_id] = InvoiceRecord(
                invoice_id=invoice_id,
                user_id=user_id,
                amount=amount,
                status=status
            )
        
        # Sample refunds
        refund_data = [
            ("REF001", "INV002", "user001", 149.99, "Product not as described", "approved"),
            ("REF002", "INV005", "user004", 399.99, "Duplicate charge", "processed"),
            ("REF003", "INV008", "user003", 499.99, "Service not used", "requested"),
        ]
        
        for refund_id, invoice_id, user_id, amount, reason, status in refund_data:
            self.refunds[refund_id] = RefundRecord(
                refund_id=refund_id,
                invoice_id=invoice_id,
                user_id=user_id,
                amount=amount,
                reason=reason,
                status=status
            )
    
    def get_user(self, user_id: str) -> Optional[UserRecord]:
        """Get user by ID"""
        return self.users.get(user_id)
    
    def get_invoice(self, invoice_id: str) -> Optional[InvoiceRecord]:
        """Get invoice by ID"""
        return self.invoices.get(invoice_id)
    
    def get_user_invoices(self, user_id: str) -> List[InvoiceRecord]:
        """Get all invoices for a user"""
        return [inv for inv in self.invoices.values() if inv.user_id == user_id]
    
    def create_refund(self, invoice_id: str, user_id: str, amount: float, reason: str) -> RefundRecord:
        """Create a new refund request"""
        refund_id = f"REF{str(uuid.uuid4())[:8].upper()}"
        
        refund = RefundRecord(
            refund_id=refund_id,
            invoice_id=invoice_id,
            user_id=user_id,
            amount=amount,
            reason=reason
        )
        
        self.refunds[refund_id] = refund
        return refund
    
    def get_refund(self, refund_id: str) -> Optional[RefundRecord]:
        """Get refund by ID"""
        return self.refunds.get(refund_id)
    
    def get_user_refunds(self, user_id: str) -> List[RefundRecord]:
        """Get all refunds for a user"""
        return [ref for ref in self.refunds.values() if ref.user_id == user_id]
    
    def update_refund_status(self, refund_id: str, status: str, approved_by: Optional[str] = None) -> bool:
        """Update refund status"""
        refund = self.refunds.get(refund_id)
        if refund:
            refund.status = status
            if approved_by:
                refund.approved_by = approved_by
            
            if status in ["approved", "processed"]:
                refund.processing_date = datetime.now()
            elif status == "completed":
                refund.completion_date = datetime.now()
            
            return True
        return False
    
    def check_refund_eligibility(self, invoice_id: str, amount: float) -> Dict[str, Any]:
        """Check if refund is eligible"""
        invoice = self.get_invoice(invoice_id)
        if not invoice:
            return {"eligible": False, "reason": "Invoice not found"}
        
        # Check if invoice is paid
        if invoice.status != "paid":
            return {"eligible": False, "reason": f"Invoice status is {invoice.status}, must be paid"}
        
        # Check refund deadline
        if invoice.refund_deadline and datetime.now() > invoice.refund_deadline:
            return {"eligible": False, "reason": "Refund deadline has passed"}
        
        # Check amount
        if amount > invoice.amount:
            return {"eligible": False, "reason": "Refund amount exceeds invoice amount"}
        
        # Check existing refunds
        existing_refunds = [r for r in self.refunds.values() if r.invoice_id == invoice_id]
        total_refunded = sum(r.amount for r in existing_refunds if r.status in ["approved", "processed", "completed"])
        
        if total_refunded + amount > invoice.amount:
            return {"eligible": False, "reason": "Total refund amount would exceed invoice amount"}
        
        return {"eligible": True, "max_refund_amount": invoice.amount - total_refunded}


class MockAccountDB:
    """Mock account database"""
    
    def __init__(self):
        self.users: Dict[str, UserRecord] = {}
        self.password_resets: Dict[str, Dict[str, Any]] = {}
        self.email_updates: Dict[str, Dict[str, Any]] = {}
        self._initialize_sample_data()
    
    def _initialize_sample_data(self) -> None:
        """Initialize sample data"""
        # Sample users (same as billing DB for consistency)
        users_data = [
            ("user001", "john.doe@example.com", "John Doe", "+1-555-0101"),
            ("user002", "jane.smith@example.com", "Jane Smith", "+1-555-0102"),
            ("user003", "bob.wilson@example.com", "Bob Wilson", "+1-555-0103"),
            ("user004", "alice.brown@example.com", "Alice Brown", "+1-555-0104"),
            ("user005", "charlie.davis@example.com", "Charlie Davis", "+1-555-0105"),
        ]
        
        for user_id, email, name, phone in users_data:
            self.users[user_id] = UserRecord(
                user_id=user_id,
                email=email,
                name=name,
                phone=phone
            )
    
    def get_user(self, user_id: str) -> Optional[UserRecord]:
        """Get user by ID"""
        return self.users.get(user_id)
    
    def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        """Get user by email"""
        for user in self.users.values():
            if user.email.lower() == email.lower():
                return user
        return None
    
    def update_user_email(self, user_id: str, new_email: str) -> bool:
        """Update user email"""
        user = self.get_user(user_id)
        if user:
            # Check if email is already taken
            existing_user = self.get_user_by_email(new_email)
            if existing_user and existing_user.user_id != user_id:
                return False
            
            user.email = new_email
            user.email_verified = False  # Require re-verification
            return True
        return False
    
    def create_password_reset_request(self, user_id: str, email: str) -> str:
        """Create password reset request"""
        reset_id = str(uuid.uuid4())
        verification_code = f"{random.randint(100000, 999999)}"
        
        self.password_resets[reset_id] = {
            "reset_id": reset_id,
            "user_id": user_id,
            "email": email,
            "verification_code": verification_code,
            "created_at": datetime.now(),
            "expires_at": datetime.now() + timedelta(hours=1),
            "used": False
        }
        
        return verification_code
    
    def verify_password_reset(self, reset_id: str, verification_code: str) -> bool:
        """Verify password reset code"""
        reset_request = self.password_resets.get(reset_id)
        if not reset_request:
            return False
        
        if reset_request["used"]:
            return False
        
        if datetime.now() > reset_request["expires_at"]:
            return False
        
        if reset_request["verification_code"] != verification_code:
            return False
        
        reset_request["used"] = True
        return True
    
    def create_email_update_request(self, user_id: str, current_email: str, new_email: str) -> str:
        """Create email update request"""
        update_id = str(uuid.uuid4())
        verification_code = f"{random.randint(100000, 999999)}"
        
        self.email_updates[update_id] = {
            "update_id": update_id,
            "user_id": user_id,
            "current_email": current_email,
            "new_email": new_email,
            "verification_code": verification_code,
            "created_at": datetime.now(),
            "expires_at": datetime.now() + timedelta(hours=24),
            "used": False
        }
        
        return verification_code
    
    def verify_email_update(self, update_id: str, verification_code: str) -> bool:
        """Verify email update code"""
        update_request = self.email_updates.get(update_id)
        if not update_request:
            return False
        
        if update_request["used"]:
            return False
        
        if datetime.now() > update_request["expires_at"]:
            return False
        
        if update_request["verification_code"] != verification_code:
            return False
        
        # Update the email
        success = self.update_user_email(
            update_request["user_id"],
            update_request["new_email"]
        )
        
        if success:
            update_request["used"] = True
        
        return success
    
    def check_user_security(self, user_id: str, email: str) -> Dict[str, Any]:
        """Check user security flags"""
        user = self.get_user(user_id)
        if not user or user.email != email:
            return {"valid": False, "reason": "User not found or email mismatch"}
        
        security_flags = []
        
        # Check recent password resets
        recent_resets = [
            r for r in self.password_resets.values()
            if r["user_id"] == user_id and 
            datetime.now() - r["created_at"] < timedelta(days=7)
        ]
        
        if len(recent_resets) > 2:
            security_flags.append("Multiple recent password reset requests")
        
        # Check recent email update attempts
        recent_updates = [
            u for u in self.email_updates.values()
            if u["user_id"] == user_id and 
            datetime.now() - u["created_at"] < timedelta(days=7)
        ]
        
        if len(recent_updates) > 1:
            security_flags.append("Multiple recent email update attempts")
        
        return {
            "valid": True,
            "security_flags": security_flags,
            "user_active": user.is_active,
            "email_verified": user.email_verified
        }


class MockTechSupportDB:
    """Mock tech support database"""
    
    def __init__(self):
        self.tickets: Dict[str, Dict[str, Any]] = {}
        self.knowledge_base: Dict[str, Dict[str, Any]] = {}
        self.product_versions: Dict[str, Dict[str, Any]] = {}
        self._initialize_sample_data()
    
    def _initialize_sample_data(self) -> None:
        """Initialize sample data"""
        # Sample tickets
        tickets_data = [
            ("TKT001", "user001", "Installation failed with error code 1001", "installation", "open"),
            ("TKT002", "user002", "Cannot connect to database", "troubleshooting", "in_progress"),
            ("TKT003", "user003", "Performance issues with large datasets", "performance", "resolved"),
            ("TKT004", "user004", "Feature request: export to PDF", "feature", "closed"),
            ("TKT005", "user005", "Login authentication not working", "bug", "open"),
        ]
        
        for ticket_id, user_id, subject, category, status in tickets_data:
            self.tickets[ticket_id] = {
                "ticket_id": ticket_id,
                "user_id": user_id,
                "subject": subject,
                "category": category,
                "status": status,
                "created_at": datetime.now() - timedelta(days=random.randint(1, 30)),
                "updated_at": datetime.now() - timedelta(hours=random.randint(1, 24)),
                "priority": random.choice(["low", "medium", "high"]),
                "description": f"Detailed description for {subject}",
                "resolution": None if status != "resolved" else f"Resolution for {subject}"
            }
        
        # Sample knowledge base articles
        kb_data = [
            ("KB001", "How to fix installation error 1001", "installation", 
             "Clear temporary files and run installer as administrator..."),
            ("KB002", "Database connection troubleshooting", "troubleshooting",
             "Check database server status and connection string..."),
            ("KB003", "Performance optimization tips", "performance",
             "Increase memory allocation and optimize queries..."),
            ("KB004", "Common login issues and solutions", "troubleshooting",
             "Reset password or clear browser cache..."),
            ("KB005", "Product configuration guide", "configuration",
             "Edit config.json file with proper settings..."),
        ]
        
        for kb_id, title, category, content in kb_data:
            self.knowledge_base[kb_id] = {
                "kb_id": kb_id,
                "title": title,
                "category": category,
                "content": content,
                "created_at": datetime.now() - timedelta(days=random.randint(1, 180)),
                "updated_at": datetime.now() - timedelta(days=random.randint(1, 30)),
                "views": random.randint(10, 1000),
                "helpful_votes": random.randint(5, 50)
            }
        
        # Sample product versions
        versions_data = [
            ("v1.0.0", "Initial release", datetime.now() - timedelta(days=365)),
            ("v1.1.0", "Bug fixes and improvements", datetime.now() - timedelta(days=180)),
            ("v1.2.0", "New features and performance improvements", datetime.now() - timedelta(days=90)),
            ("v1.2.1", "Critical bug fix", datetime.now() - timedelta(days=30)),
            ("v1.3.0", "Latest release with major features", datetime.now() - timedelta(days=7)),
        ]
        
        for version, description, release_date in versions_data:
            self.product_versions[version] = {
                "version": version,
                "description": description,
                "release_date": release_date,
                "is_latest": version == "v1.3.0",
                "download_url": f"https://downloads.example.com/{version}",
                "changelog": f"Changelog for {version}..."
            }
    
    def create_ticket(self, user_id: str, subject: str, category: str, description: str) -> str:
        """Create a new support ticket"""
        ticket_id = f"TKT{str(uuid.uuid4())[:8].upper()}"
        
        self.tickets[ticket_id] = {
            "ticket_id": ticket_id,
            "user_id": user_id,
            "subject": subject,
            "category": category,
            "status": "open",
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
            "priority": "medium",
            "description": description,
            "resolution": None
        }
        
        return ticket_id
    
    def get_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        """Get ticket by ID"""
        return self.tickets.get(ticket_id)
    
    def get_user_tickets(self, user_id: str) -> List[Dict[str, Any]]:
        """Get all tickets for a user"""
        return [ticket for ticket in self.tickets.values() if ticket["user_id"] == user_id]
    
    def update_ticket_status(self, ticket_id: str, status: str, resolution: Optional[str] = None) -> bool:
        """Update ticket status"""
        ticket = self.tickets.get(ticket_id)
        if ticket:
            ticket["status"] = status
            ticket["updated_at"] = datetime.now()
            if resolution:
                ticket["resolution"] = resolution
            return True
        return False
    
    def search_knowledge_base(self, query: str, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search knowledge base"""
        query_lower = query.lower()
        results = []
        
        for article in self.knowledge_base.values():
            # Filter by category if specified
            if category and article["category"] != category:
                continue
            
            # Simple text search
            if (query_lower in article["title"].lower() or 
                query_lower in article["content"].lower()):
                results.append(article)
        
        # Sort by relevance (simple heuristic)
        results.sort(key=lambda x: (
            query_lower in x["title"].lower(),
            x["helpful_votes"],
            x["views"]
        ), reverse=True)
        
        return results[:5]  # Return top 5 results
    
    def get_latest_version(self) -> Dict[str, Any]:
        """Get latest product version"""
        for version in self.product_versions.values():
            if version["is_latest"]:
                return version
        return {}
    
    def get_version_info(self, version: str) -> Optional[Dict[str, Any]]:
        """Get specific version info"""
        return self.product_versions.get(version)
    
    def get_all_versions(self) -> List[Dict[str, Any]]:
        """Get all product versions"""
        versions = list(self.product_versions.values())
        versions.sort(key=lambda x: x["release_date"], reverse=True)
        return versions
    
    def get_ticket_statistics(self) -> Dict[str, Any]:
        """Get ticket statistics"""
        total_tickets = len(self.tickets)
        status_counts = {}
        category_counts = {}
        
        for ticket in self.tickets.values():
            status = ticket["status"]
            category = ticket["category"]
            
            status_counts[status] = status_counts.get(status, 0) + 1
            category_counts[category] = category_counts.get(category, 0) + 1
        
        return {
            "total_tickets": total_tickets,
            "status_breakdown": status_counts,
            "category_breakdown": category_counts,
            "knowledge_base_articles": len(self.knowledge_base),
            "product_versions": len(self.product_versions)
        }
