from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
import httpx
from openai import OpenAI
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, or_, select

from app.assistant import ask_catalog, chat_with_assistant, get_openai_client
from app.database import create_db_and_tables, get_session, seed_db
from app.importer import get_http_client, import_products_from_url
from app.models import (
    AssistantAskRequest,
    AssistantAskResponse,
    AssistantChatRequest,
    AssistantChatResponse,
    Customer,
    CustomerCreate,
    CustomerRead,
    CustomerUpdate,
    Order,
    OrderCreate,
    OrderRead,
    Product,
    ProductCreate,
    ProductImportRequest,
    ProductImportResponse,
    ProductUpdate,
)
from app.orders import create_order_record, to_order_read


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_db_and_tables()
    seed_db()
    yield


app = FastAPI(title="Minimal E-Commerce API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


# --- Products ---


@app.post("/products", response_model=Product, status_code=status.HTTP_201_CREATED)
def create_product(
    payload: ProductCreate, session: Session = Depends(get_session)
) -> Product:
    product = Product.model_validate(payload)
    session.add(product)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Product with sku '{payload.sku}' already exists.",
        )
    session.refresh(product)
    return product


@app.get("/products", response_model=list[Product])
def list_products(
    q: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    min_price: Optional[float] = Query(default=None, ge=0),
    max_price: Optional[float] = Query(default=None, ge=0),
    session: Session = Depends(get_session),
) -> list[Product]:
    stmt = select(Product)
    if q:
        pattern = f"%{q}%"
        stmt = stmt.where(
            or_(
                col(Product.name).ilike(pattern),
                col(Product.description).ilike(pattern),
                col(Product.sku).ilike(pattern),
            )
        )
    if category:
        stmt = stmt.where(col(Product.category) == category)
    if min_price is not None:
        stmt = stmt.where(col(Product.price) >= min_price)
    if max_price is not None:
        stmt = stmt.where(col(Product.price) <= max_price)
    return list(session.exec(stmt).all())


@app.get("/products/{product_id}", response_model=Product)
def get_product(product_id: int, session: Session = Depends(get_session)) -> Product:
    product = session.get(Product, product_id)
    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    return product


@app.patch("/products/{product_id}", response_model=Product)
def update_product(
    product_id: int, payload: ProductUpdate, session: Session = Depends(get_session)
) -> Product:
    product = session.get(Product, product_id)
    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")

    updates = payload.model_dump(exclude_unset=True)
    for key, value in updates.items():
        setattr(product, key, value)

    session.add(product)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Product with sku '{payload.sku}' already exists.",
        )
    session.refresh(product)
    return product


@app.delete("/products/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_product(product_id: int, session: Session = Depends(get_session)) -> None:
    product = session.get(Product, product_id)
    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    session.delete(product)
    session.commit()


@app.post("/products/import-from-url", response_model=ProductImportResponse)
def import_products(
    payload: ProductImportRequest,
    request: Request,
    session: Session = Depends(get_session),
    http_client: httpx.Client = Depends(get_http_client),
) -> ProductImportResponse:
    llm_factory = request.app.dependency_overrides.get(get_openai_client, get_openai_client)
    return import_products_from_url(
        url=payload.url,
        dry_run=payload.dry_run,
        session=session,
        http_client=http_client,
        llm_client_factory=llm_factory,
    )


# --- Customers ---


@app.post("/customers", response_model=CustomerRead, status_code=status.HTTP_201_CREATED)
def create_customer(
    payload: CustomerCreate, session: Session = Depends(get_session)
) -> Customer:
    customer = Customer.model_validate(payload)
    session.add(customer)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Customer with email '{payload.email}' already exists.",
        )
    session.refresh(customer)
    return customer


@app.get("/customers", response_model=CustomerRead | list[CustomerRead])
def find_customers(
    email: Optional[str] = Query(default=None),
    session: Session = Depends(get_session),
) -> Customer | list[Customer]:
    if email is not None:
        customer = session.exec(select(Customer).where(col(Customer.email) == email)).first()
        if not customer:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found."
            )
        return customer
    return list(session.exec(select(Customer)).all())


@app.get("/customers/{customer_id}", response_model=CustomerRead)
def get_customer(customer_id: int, session: Session = Depends(get_session)) -> Customer:
    customer = session.get(Customer, customer_id)
    if not customer:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")
    return customer


@app.patch("/customers/{customer_id}", response_model=CustomerRead)
def update_customer(
    customer_id: int, payload: CustomerUpdate, session: Session = Depends(get_session)
) -> Customer:
    customer = session.get(Customer, customer_id)
    if not customer:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")

    updates = payload.model_dump(exclude_unset=True)
    for key, value in updates.items():
        setattr(customer, key, value)

    session.add(customer)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Customer with email '{payload.email}' already exists.",
        )
    session.refresh(customer)
    return customer


# --- Orders ---


@app.post("/orders", response_model=OrderRead, status_code=status.HTTP_201_CREATED)
def create_order(
    payload: OrderCreate, session: Session = Depends(get_session)
) -> OrderRead:
    return create_order_record(payload, session)


@app.get("/orders/{order_id}", response_model=OrderRead)
def get_order(order_id: int, session: Session = Depends(get_session)) -> OrderRead:
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found.")
    return to_order_read(order)


@app.get("/customers/{customer_id}/orders", response_model=list[OrderRead])
def get_customer_orders(
    customer_id: int, session: Session = Depends(get_session)
) -> list[OrderRead]:
    customer = session.get(Customer, customer_id)
    if not customer:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Customer not found.")
    orders = session.exec(select(Order).where(col(Order.customer_id) == customer_id)).all()
    return [to_order_read(order) for order in orders]


# --- Assistant ---


@app.post("/assistant/ask", response_model=AssistantAskResponse)
def assistant_ask(
    payload: AssistantAskRequest,
    session: Session = Depends(get_session),
    client: OpenAI = Depends(get_openai_client),
) -> AssistantAskResponse:
    return ask_catalog(question=payload.question, session=session, client=client)


@app.post("/assistant/chat", response_model=AssistantChatResponse)
def assistant_chat(
    payload: AssistantChatRequest,
    session: Session = Depends(get_session),
    client: OpenAI = Depends(get_openai_client),
) -> AssistantChatResponse:
    return chat_with_assistant(
        message=payload.message,
        session_id=payload.session_id,
        session=session,
        client=client,
    )
