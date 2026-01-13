import asyncio

from app.flow.paper_flow import PaperFlow
from app.logger import logger


async def main():
    # Initialize the flow
    flow = PaperFlow()

    # Input data path
    data_path = "test_data.csv"

    print(f"Starting Paper Generation Flow with data: {data_path}")

    # Execute
    result = await flow.execute(data_path)

    print("=" * 50)
    print("FINAL OUTPUT")
    print("=" * 50)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
