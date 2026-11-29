from noema.core.ids import IdAllocator
from noema.core.manifest import Directory, ShardManifest


def test_block_allocation():
    alloc = IdAllocator()
    block = alloc.reserve_block(size=1024, owner="shard-0")

    assert block.start == 1
    assert block.end == 1025

    nid = alloc.allocate("shard-0")
    assert nid == 1
    assert 0 <= nid < 2**64


def test_directory_finds_shard():
    directory = Directory()
    directory.register(
        ShardManifest(
            shard_id="shard-0",
            id_start=1,
            id_end=1025,
            host="server-a",
        )
    )

    found = directory.find(500)
    assert found is not None
    assert found.shard_id == "shard-0"

    missing = directory.find(5000)
    assert missing is None


if __name__ == "__main__":
    test_block_allocation()
    test_directory_finds_shard()
    print("ID and directory tests passed")
