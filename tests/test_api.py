import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from app.database import get_session, seed_db
from app.main import app
from app.models import Customer, Order, Product


@pytest.fixture()
def test_engine(tmp_path: Path):
    db_file = tmp_path / "test_ecommerce.db"
    engine = create_engine(
        f"sqlite:///{db_file}", connect_args={"check_same_thread": False}
    )
    SQLModel.metadata.create_all(engine)
    seed_db(target_engine=engine)
    return engine


@pytest.fixture()
def client(test_engine):
    def _override_get_session():
        with Session(test_engine) as session:
            yield session

    app.dependency_overrides[get_session] = _override_get_session
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_seed_data_loaded_and_idempotent(test_engine):
    with Session(test_engine) as session:
        products = session.exec(select(Product)).all()
        customers = session.exec(select(Customer)).all()
        orders = session.exec(select(Order)).all()

    assert len(products) == 12
    assert len(customers) == 3
    assert len(orders) == 2

    # Calling seed_db again should not duplicate records
    seed_db(target_engine=test_engine)
    with Session(test_engine) as session:
        assert len(session.exec(select(Product)).all()) == 12
        assert len(session.exec(select(Customer)).all()) == 3
        assert len(session.exec(select(Order)).all()) == 2


def test_seed_db_handles_null_fields_case_insensitive_email_and_order_items(tmp_path: Path):
    seed_file = tmp_path / "seed_nulls.json"
    seed_file.write_text(
        json.dumps(
            {
                "products": [
                    {
                        "name": "Cable",
                        "description": None,
                        "price": 12.5,
                        "stock": 5,
                        "category": "Accessories",
                        "sku": "ACC-CBL-1",
                        "attributes": None,
                    }
                ],
                "customers": [
                    {
                        "name": "Test User",
                        "email": "User@Example.COM",
                        "phone": "+1-555-0100",
                        "address": "1 Main St",
                    }
                ],
                "orders": [
                    {
                        "customer_email": "user@example.com",
                        "status": "confirmed",
                        "items": [{"sku": "ACC-CBL-1", "quantity": 2}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    engine = create_engine(
        f"sqlite:///{tmp_path / 'nulls.db'}", connect_args={"check_same_thread": False}
    )
    SQLModel.metadata.create_all(engine)
    seed_db(target_engine=engine, seed_path=seed_file)

    with Session(engine) as session:
        product = session.exec(select(Product)).first()
        order = session.exec(select(Order)).first()
        assert product is not None
        assert product.description == ""
        assert product.attributes == "{}"
        assert product.stock == 3
        assert order is not None
        assert order.total_amount == 25.0
        assert len(order.items) == 1
        assert order.items[0].order_id == order.id
        assert order.items[0].product_id == product.id


def test_seed_db_rejects_invalid_quantity_and_rolls_back(tmp_path: Path):
    for bad_qty in (0, -1, 10):
        seed_file = tmp_path / f"seed_bad_{bad_qty}.json"
        seed_file.write_text(
            json.dumps(
                {
                    "products": [
                        {
                            "name": "Cable",
                            "price": 12.5,
                            "stock": 2,
                            "category": "Accessories",
                            "sku": "ACC-CBL-1",
                        }
                    ],
                    "customers": [
                        {
                            "name": "Test User",
                            "email": "user@example.com",
                            "phone": "+1-555-0100",
                            "address": "1 Main St",
                        }
                    ],
                    "orders": [
                        {
                            "customer_email": "user@example.com",
                            "items": [{"sku": "ACC-CBL-1", "quantity": bad_qty}],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        engine = create_engine(
            f"sqlite:///{tmp_path / f'bad_{bad_qty}.db'}",
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(engine)
        with pytest.raises(ValueError):
            seed_db(target_engine=engine, seed_path=seed_file)

        with Session(engine) as session:
            assert session.exec(select(Product)).all() == []
            assert session.exec(select(Customer)).all() == []
            assert session.exec(select(Order)).all() == []


def test_product_crud_and_filters(client: TestClient):
    payload = {
        "name": "UltraPad Pro",
        "description": "11-inch drawing tablet",
        "price": 599.0,
        "stock": 8,
        "category": "Electronics",
        "sku": "ELEC-TAB-099",
        "attributes": {"screen": "11-inch", "stylus": True},
        "source_url": "https://example.com/ultrapad",
    }
    res = client.post("/products", json=payload)
    assert res.status_code == 201
    created = res.json()
    product_id = created["id"]
    assert json.loads(created["attributes"]) == {"screen": "11-inch", "stylus": True}

    # Filter by category and q
    res = client.get("/products", params={"category": "Electronics", "q": "UltraPad"})
    assert res.status_code == 200
    assert len(res.json()) == 1
    assert res.json()[0]["sku"] == "ELEC-TAB-099"

    # Filter by price range
    res = client.get("/products", params={"min_price": 500, "max_price": 650})
    assert res.status_code == 200
    assert any(p["id"] == product_id for p in res.json())

    # Get single
    res = client.get(f"/products/{product_id}")
    assert res.status_code == 200
    assert res.json()["name"] == "UltraPad Pro"

    # Patch
    res = client.patch(f"/products/{product_id}", json={"price": 549.0, "stock": 10})
    assert res.status_code == 200
    assert res.json()["price"] == 549.0
    assert res.json()["stock"] == 10

    # Delete
    res = client.delete(f"/products/{product_id}")
    assert res.status_code == 204
    assert client.get(f"/products/{product_id}").status_code == 404


def test_customer_crud_and_email_lookup(client: TestClient):
    res = client.post(
        "/customers",
        json={
            "name": "Dana Lee",
            "email": "dana@example.com",
            "phone": "+1-555-0199",
            "address": "101 Pine St, Portland, OR",
        },
    )
    assert res.status_code == 201
    customer_id = res.json()["id"]

    res = client.get(f"/customers/{customer_id}")
    assert res.status_code == 200
    assert res.json()["email"] == "dana@example.com"

    res = client.get("/customers", params={"email": "dana@example.com"})
    assert res.status_code == 200
    assert res.json()["id"] == customer_id

    res = client.patch(f"/customers/{customer_id}", json={"phone": "+1-555-0200"})
    assert res.status_code == 200
    assert res.json()["phone"] == "+1-555-0200"


def test_order_creation_existing_and_guest_customer(client: TestClient):
    products = client.get("/products").json()
    p1 = products[0]
    p2 = products[1]
    initial_stock_1 = p1["stock"]
    initial_stock_2 = p2["stock"]

    # Guest checkout creates a new customer
    res = client.post(
        "/orders",
        json={
            "name": "Guest Buyer",
            "email": "guest@example.com",
            "phone": "+1-555-0300",
            "address": "22 Baker St",
            "items": [
                {"product_id": p1["id"], "quantity": 1},
                {"product_id": p2["id"], "quantity": 2},
            ],
        },
    )
    assert res.status_code == 201
    order = res.json()
    expected_total = round(p1["price"] * 1 + p2["price"] * 2, 2)
    assert order["total_amount"] == expected_total
    assert len(order["items"]) == 2

    # Verify stock deducted
    assert client.get(f"/products/{p1['id']}").json()["stock"] == initial_stock_1 - 1
    assert client.get(f"/products/{p2['id']}").json()["stock"] == initial_stock_2 - 2

    # Guest checkout with same email reuses the same customer
    res2 = client.post(
        "/orders",
        json={
            "email": "guest@example.com",
            "items": [{"product_id": p1["id"], "quantity": 1}],
        },
    )
    assert res2.status_code == 201
    assert res2.json()["customer_id"] == order["customer_id"]

    # Fetch order and customer orders
    assert client.get(f"/orders/{order['id']}").status_code == 200
    cust_orders = client.get(f"/customers/{order['customer_id']}/orders")
    assert cust_orders.status_code == 200
    assert len(cust_orders.json()) == 2


# --- Adversarial Edge-Case Tests ---


def test_order_exceeding_stock_fails_and_rolls_back(client: TestClient):
    products = client.get("/products").json()
    p1 = products[0]
    p2 = products[1]
    initial_stock_1 = p1["stock"]
    initial_stock_2 = p2["stock"]

    # p1 has enough stock, p2 does not -> entire transaction must roll back
    res = client.post(
        "/orders",
        json={
            "customer_id": 1,
            "items": [
                {"product_id": p1["id"], "quantity": 1},
                {"product_id": p2["id"], "quantity": initial_stock_2 + 5},
            ],
        },
    )
    assert res.status_code == 409
    assert client.get(f"/products/{p1['id']}").json()["stock"] == initial_stock_1
    assert client.get(f"/products/{p2['id']}").json()["stock"] == initial_stock_2


def test_order_duplicate_product_lines_exceeding_stock_fails(client: TestClient):
    p1 = client.get("/products").json()[0]
    half_plus = (p1["stock"] // 2) + 1
    res = client.post(
        "/orders",
        json={
            "customer_id": 1,
            "items": [
                {"product_id": p1["id"], "quantity": half_plus},
                {"product_id": p1["id"], "quantity": half_plus},
            ],
        },
    )
    assert res.status_code == 409
    assert client.get(f"/products/{p1['id']}").json()["stock"] == p1["stock"]


def test_negative_and_zero_quantity_or_price_rejected(client: TestClient):
    p1 = client.get("/products").json()[0]

    for bad_qty in (0, -3):
        res = client.post(
            "/orders",
            json={"customer_id": 1, "items": [{"product_id": p1["id"], "quantity": bad_qty}]},
        )
        assert res.status_code == 422

    for bad_price in (0, -10.5):
        res = client.post(
            "/products",
            json={
                "name": "Bad Product",
                "description": "Invalid price",
                "price": bad_price,
                "stock": 5,
                "category": "Test",
                "sku": f"BAD-{bad_price}",
            },
        )
        assert res.status_code == 422

    res = client.post(
        "/products",
        json={
            "name": "Negative Stock",
            "description": "Invalid stock",
            "price": 10.0,
            "stock": -1,
            "category": "Test",
            "sku": "BAD-STK",
        },
    )
    assert res.status_code == 422


def test_order_nonexistent_product_or_customer(client: TestClient):
    p1 = client.get("/products").json()[0]

    res = client.post(
        "/orders",
        json={"customer_id": 99999, "items": [{"product_id": p1["id"], "quantity": 1}]},
    )
    assert res.status_code == 404

    res = client.post(
        "/orders",
        json={"customer_id": 1, "items": [{"product_id": 99999, "quantity": 1}]},
    )
    assert res.status_code == 404


def test_duplicate_sku_and_email_rejected(client: TestClient):
    existing_product = client.get("/products").json()[0]
    res = client.post(
        "/products",
        json={
            "name": "Dup SKU",
            "description": "Duplicate",
            "price": 19.99,
            "stock": 5,
            "category": "Electronics",
            "sku": existing_product["sku"],
        },
    )
    assert res.status_code == 409

    res = client.post(
        "/customers",
        json={
            "name": "Dup Email",
            "email": "alice@example.com",
            "phone": "+1-555-9999",
            "address": "Somewhere",
        },
    )
    assert res.status_code == 409


def test_server_side_price_calculation_ignores_client_prices(client: TestClient):
    p1 = client.get("/products").json()[0]
    res = client.post(
        "/orders",
        json={
            "customer_id": 1,
            "total_amount": 0.01,
            "items": [{"product_id": p1["id"], "quantity": 2, "unit_price": 0.01}],
        },
    )
    assert res.status_code == 201
    order = res.json()
    assert order["total_amount"] == round(p1["price"] * 2, 2)
    assert order["items"][0]["unit_price"] == p1["price"]
