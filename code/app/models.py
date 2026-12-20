from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any, Optional, Union
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import field_validator
from sqlmodel import Field, Relationship, SQLModel
from sqlmodel.main import SQLModelConfig


def _serialize_attributes(value: Union[dict[str, Any], str, None]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, dict):
        return json.dumps(value)
    return value


class OrderStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    SHIPPED = "shipped"
    CANCELLED = "cancelled"


class ProductBase(SQLModel):
    name: str = Field(min_length=1)
    description: str = ""
    price: float = Field(gt=0)
    stock: int = Field(ge=0)
    category: str = Field(min_length=1, index=True)
    sku: str = Field(min_length=1, unique=True, index=True)
    source_url: Optional[str] = None


class Product(ProductBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    attributes: str = Field(default="{}")


class ProductCreate(ProductBase):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "name": "Wireless Mechanical Keyboard",
                "description": "Compact 75% Bluetooth mechanical keyboard",
                "price": 89.99,
                "stock": 25,
                "category": "Electronics",
                "sku": "KB-75-WL-001",
                "attributes": {"color": "black", "switch": "brown"},
                "source_url": "https://example.com/products/kb-75",
            }
        },
    )

    attributes: Union[dict[str, Any], str] = "{}"

    @field_validator("attributes", mode="before")
    @classmethod
    def normalize_attributes(cls, v: Union[dict[str, Any], str]) -> str:
        return _serialize_attributes(v) or "{}"


class ProductUpdate(SQLModel):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "name": "Wireless Mechanical Keyboard Pro",
                "price": 99.99,
                "stock": 20,
            }
        },
    )

    name: Optional[str] = Field(default=None, min_length=1)
    description: Optional[str] = None
    price: Optional[float] = Field(default=None, gt=0)
    stock: Optional[int] = Field(default=None, ge=0)
    category: Optional[str] = Field(default=None, min_length=1)
    sku: Optional[str] = Field(default=None, min_length=1)
    attributes: Optional[Union[dict[str, Any], str]] = None
    source_url: Optional[str] = None

    @field_validator("attributes", mode="before")
    @classmethod
    def normalize_attributes(cls, v: Union[dict[str, Any], str, None]) -> Optional[str]:
        return _serialize_attributes(v)


class CustomerBase(SQLModel):
    name: str = Field(min_length=1)
    email: str = Field(min_length=3, unique=True, index=True)
    phone: str = Field(min_length=1)
    address: str = Field(min_length=1)


class Customer(CustomerBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    orders: list["Order"] = Relationship(back_populates="customer")


class CustomerCreate(CustomerBase):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "name": "Ayesha Rahman",
                "email": "ayesha.rahman@example.com",
                "phone": "+8801711000000",
                "address": "House 12, Road 5, Dhanmondi, Dhaka",
            }
        },
    )


class CustomerUpdate(SQLModel):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "phone": "+8801711999999",
                "address": "House 24, Road 8, Banani, Dhaka",
            }
        },
    )

    name: Optional[str] = Field(default=None, min_length=1)
    email: Optional[str] = Field(default=None, min_length=3)
    phone: Optional[str] = Field(default=None, min_length=1)
    address: Optional[str] = Field(default=None, min_length=1)


class CustomerRead(CustomerBase):
    id: int


class Order(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    customer_id: int = Field(foreign_key="customer.id", index=True)
    total_amount: float = Field(ge=0)
    status: OrderStatus = Field(default=OrderStatus.PENDING)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    customer: Optional[Customer] = Relationship(back_populates="orders")
    items: list["OrderItem"] = Relationship(back_populates="order")


class OrderItem(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    order_id: int = Field(foreign_key="order.id", index=True)
    product_id: int = Field(foreign_key="product.id")
    quantity: int = Field(gt=0)
    unit_price: float = Field(gt=0)

    order: Optional[Order] = Relationship(back_populates="items")


class OrderItemCreate(SQLModel):
    product_id: int
    quantity: int = Field(gt=0)


class OrderCreate(SQLModel):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "customer_id": 1,
                "items": [
                    {"product_id": 1, "quantity": 2},
                ],
            }
        },
    )

    customer_id: Optional[int] = None
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    items: list[OrderItemCreate] = Field(min_length=1)


class OrderItemRead(SQLModel):
    id: int
    product_id: int
    quantity: int
    unit_price: float


class OrderRead(SQLModel):
    id: int
    customer_id: int
    total_amount: float
    status: OrderStatus
    created_at: datetime
    items: list[OrderItemRead] = Field(default_factory=list)


class AssistantAskRequest(SQLModel):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "question": "Which laptops do you have in stock and how much do they cost?",
            }
        },
    )

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def validate_question_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Question must not be empty or whitespace.")
        return stripped


class AssistantAskResponse(SQLModel):
    answer: str
    matched_product_ids: list[int] = Field(default_factory=list)


class ChatSession(SQLModel, table=True):
    id: str = Field(default_factory=lambda: uuid4().hex, primary_key=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ChatMessage(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(foreign_key="chatsession.id", index=True)
    role: str = Field(min_length=1)
    content: Optional[str] = None
    tool_calls_json: Optional[str] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AssistantChatRequest(SQLModel):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "message": "Do you have any wireless headphones under $300?",
                "session_id": None,
            }
        },
    )

    message: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def validate_message_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Message must not be empty or whitespace.")
        return stripped

    @field_validator("session_id")
    @classmethod
    def validate_session_id_not_blank(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        stripped = v.strip()
        if not stripped:
            raise ValueError("session_id must not be blank.")
        return stripped


class AssistantChatResponse(SQLModel):
    session_id: str
    reply: str
    tool_calls: list[str] = Field(default_factory=list)
    order_id: Optional[int] = None


class ProductImportRequest(SQLModel):
    model_config = SQLModelConfig(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "url": "https://example.com/catalog.html",
                "dry_run": False,
            }
        },
    )

    url: str = Field(min_length=1, max_length=2048)
    dry_run: bool = False

    @field_validator("url")
    @classmethod
    def validate_http_url(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("url must be a valid http/https URL without whitespace.")
        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError("url must be a valid http/https URL with a host.")
        return cleaned


class ImportedProductPreview(SQLModel):
    id: Optional[int] = None
    name: str
    description: str = ""
    price: float
    stock: int
    category: str
    sku: str
    attributes: dict[str, Any] = Field(default_factory=dict)
    source_url: str


class ProductImportSkipped(SQLModel):
    sku: str
    name: str
    reason: str


class ProductImportResponse(SQLModel):
    url: str
    dry_run: bool
    extracted_count: int
    imported_count: int
    skipped_count: int
    products: list[ImportedProductPreview] = Field(default_factory=list)
    skipped: list[ProductImportSkipped] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
