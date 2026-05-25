"""
Database setup script
Initializes database and creates initial admin user
"""
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import select
from passlib.context import CryptContext
import uuid

from src.utils.db import init_db, get_db_session
from src.models import User, UserRole
from config.settings import settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


async def create_admin_user(session, email: str, username: str, password: str):
    """Create initial admin user"""
    # Check if user already exists
    result = await session.execute(select(User).where(User.email == email))
    existing_user = result.scalar_one_or_none()
    
    if existing_user:
        print(f"✗ User {email} already exists")
        return existing_user
    
    # Create admin user
    admin_user = User(
        id=str(uuid.uuid4()),
        email=email,
        username=username,
        hashed_password=pwd_context.hash(password),
        role=UserRole.ADMIN,
        is_active=True,
        access_level="admin"
    )
    
    session.add(admin_user)
    await session.commit()
    
    print(f"✓ Created admin user: {email}")
    return admin_user


async def setup_database():
    """Main setup function"""
    print("=" * 60)
    print("AKIS Database Setup")
    print("=" * 60)
    
    # Initialize database tables
    print("\n1. Creating database tables...")
    try:
        await init_db()
        print("✓ Database tables created successfully")
    except Exception as e:
        print(f"✗ Error creating tables: {e}")
        return False
    
    # Create admin user
    print("\n2. Creating admin user...")
    try:
        session = await get_db_session()
        
        # Get admin credentials from environment or use defaults
        admin_email = input("Enter admin email (default: admin@akis.local): ").strip() or "admin@akis.local"
        admin_username = input("Enter admin username (default: admin): ").strip() or "admin"
        admin_password = input("Enter admin password (default: admin123): ").strip() or "admin123"
        
        if admin_password == "admin123":
            print("⚠ WARNING: Using default password. Please change it in production!")
        
        await create_admin_user(session, admin_email, admin_username, admin_password)
        await session.close()
        
    except Exception as e:
        print(f"✗ Error creating admin user: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✓ Database setup completed successfully!")
    print("=" * 60)
    print(f"\nAdmin Credentials:")
    print(f"  Email:    {admin_email}")
    print(f"  Username: {admin_username}")
    print(f"  Password: {admin_password}")
    print("\nYou can now start the application with:")
    print("  docker-compose up -d")
    print("\nOr run migrations with:")
    print("  alembic upgrade head")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    success = asyncio.run(setup_database())
    sys.exit(0 if success else 1)