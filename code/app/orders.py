from fastapi import HTTPException, status
from sqlalchemy import func
from sqlmodel import Session, col, select

from app.models import (
    Customer,
    Order,
    OrderCreate,
    OrderItem,
    OrderItemRead,
    OrderRead,
    Product,
)


def to_order_read(order: Order) -> OrderRead:
    """Serialize an Order ORM instance and its items into OrderRead."""
    assert order.id is not None
    items: list[OrderItemRead] = []
    for item in order.items:
        assert item.id is not None
        items.append(
            OrderItemRead(
                id=item.id,
                product_id=item.product_id,
                quantity=item.quantity,
                unit_price=item.unit_price,
            )
        )
    return OrderRead(
        id=order.id,
        customer_id=order.customer_id,
        total_amount=order.total_amount,
        status=order.status,
        created_at=order.created_at,
        items=items,
    )


def resolve_customer(payload: OrderCreate, session: Session) -> Customer:
    """Resolve an existing customer by ID/email or create a new guest customer."""
    if payload.customer_id is not None:
        customer = session.get(Customer, payload.customer_id)
        if not customer:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Customer {payload.customer_id} not found.",
            )
        return customer

    email = (payload.email or "").strip()
    if not email:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Either customer_id or guest email must be provided.",
        )

    existing = session.exec(
        select(Customer).where(func.lower(col(Customer.email)) == email.lower())
    ).first()
    if existing:
        return existing

    name = (payload.name or "").strip()
    phone = (payload.phone or "").strip()
    address = (payload.address or "").strip()
    if not name or not phone or not address:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Guest checkout requires name, email, phone, and address for new customers.",
        )

    customer = Customer(
        name=name,
        email=email,
        phone=phone,
        address=address,
    )
    session.add(customer)
    session.flush()
    return customer


def create_order_record(payload: OrderCreate, session: Session) -> OrderRead:
    """Validate stock, compute server-side totals, and persist an order atomically."""
    try:
        customer = resolve_customer(payload, session)

        # Aggregate requested quantities per product_id so duplicate line items
        # are validated against total stock atomically.
        qty_by_product: dict[int, int] = {}
        for item in payload.items:
            qty_by_product[item.product_id] = (
                qty_by_product.get(item.product_id, 0) + item.quantity
            )

        products_by_id: dict[int, Product] = {}
        for product_id, total_qty in qty_by_product.items():
            product = session.get(Product, product_id)
            if not product:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Product {product_id} not found.",
                )
            if product.stock < total_qty:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=(
                        f"Insufficient stock for product '{product.name}' "
                        f"(requested {total_qty}, available {product.stock})."
                    ),
                )
            products_by_id[product_id] = product

        assert customer.id is not None
        total_amount = round(
            sum(products_by_id[item.product_id].price * item.quantity for item in payload.items),
            2,
        )
        order = Order(
            customer_id=customer.id,
            total_amount=total_amount,
        )
        session.add(order)
        session.flush()
        assert order.id is not None

        for item in payload.items:
            product = products_by_id[item.product_id]
            assert product.id is not None
            product.stock -= item.quantity
            session.add(
                OrderItem(
                    order_id=order.id,
                    product_id=product.id,
                    quantity=item.quantity,
                    unit_price=product.price,
                )
            )

        session.commit()
        session.refresh(order)
        return to_order_read(order)
    except HTTPException:
        session.rollback()
        raise
