import json
from pathlib import Path
from typing import Generator

from sqlalchemy import Engine
from sqlmodel import Session, SQLModel, create_engine, select

from app.models import Customer, Order, OrderItem, OrderStatus, Product

DATABASE_URL = "sqlite:///./ecommerce.db"
DEFAULT_SEED_PATH = Path(__file__).resolve().parent.parent.parent / "fixtures" / "seed_data.json"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})


def create_db_and_tables(target_engine: Engine = engine) -> None:
    SQLModel.metadata.create_all(target_engine)


def seed_db(target_engine: Engine = engine, seed_path: Path = DEFAULT_SEED_PATH) -> None:
    if not seed_path.exists():
        return

    with Session(target_engine) as session:
        has_products = session.exec(select(Product).limit(1)).first() is not None
        has_customers = session.exec(select(Customer).limit(1)).first() is not None
        has_orders = session.exec(select(Order).limit(1)).first() is not None
        if has_products or has_customers or has_orders:
            return

        data = json.loads(seed_path.read_text(encoding="utf-8"))

        products_by_sku: dict[str, Product] = {}
        for item in data.get("products", []):
            attrs = item.get("attributes")
            if isinstance(attrs, dict):
                attrs_json = json.dumps(attrs)
            elif isinstance(attrs, str) and attrs.strip():
                attrs_json = attrs
            else:
                attrs_json = "{}"
            product = Product(
                name=item["name"],
                description=item.get("description") or "",
                price=item["price"],
                stock=item["stock"],
                category=item["category"],
                sku=item["sku"],
                attributes=attrs_json,
                source_url=item.get("source_url"),
            )
            session.add(product)
            products_by_sku[product.sku] = product

        customers_by_email: dict[str, Customer] = {}
        for item in data.get("customers", []):
            customer = Customer(
                name=item["name"],
                email=item["email"],
                phone=item["phone"],
                address=item["address"],
            )
            session.add(customer)
            customers_by_email[customer.email.strip().lower()] = customer

        session.flush()

        for order_data in data.get("orders", []):
            customer = customers_by_email[order_data["customer_email"].strip().lower()]
            assert customer.id is not None
            order_lines: list[tuple[int, int, float]] = []
            total_amount = 0.0

            for line in order_data["items"]:
                product = products_by_sku[line["sku"]]
                assert product.id is not None
                raw_qty = line["quantity"]
                if isinstance(raw_qty, bool) or not isinstance(raw_qty, int) or raw_qty <= 0:
                    raise ValueError(
                        f"Seed order quantity for SKU '{product.sku}' must be a positive integer."
                    )
                qty = raw_qty
                if product.stock < qty:
                    raise ValueError(
                        f"Insufficient stock to seed order for SKU '{product.sku}' "
                        f"(requested {qty}, available {product.stock})."
                    )
                product.stock -= qty
                total_amount += product.price * qty
                order_lines.append((product.id, qty, product.price))

            order = Order(
                customer_id=customer.id,
                total_amount=round(total_amount, 2),
                status=OrderStatus(order_data.get("status", "pending")),
            )
            session.add(order)
            session.flush()
            assert order.id is not None

            for product_id, qty, unit_price in order_lines:
                session.add(
                    OrderItem(
                        order_id=order.id,
                        product_id=product_id,
                        quantity=qty,
                        unit_price=unit_price,
                    )
                )

        session.commit()


def get_session() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session
