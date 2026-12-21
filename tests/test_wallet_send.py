"""wallet_send signs with the real eth-account and hands the node the raw bytes.

The node, the vault and the RPC URL are stubbed; the signing library is not,
because the defect this pins was an attribute that eth-account renamed
(``rawTransaction`` became ``raw_transaction`` in 0.13): every mocked signer
kept answering to the old name while every real send failed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("web3")

from eth_account import Account
from hexbytes import HexBytes
from web3 import Web3

from olano.tools import wallet_tools


@pytest.fixture
def hot_wallet(monkeypatch):
    sender = Account.create()
    sent: list[bytes] = []

    def _send_raw(raw: bytes) -> HexBytes:
        sent.append(bytes(raw))
        return HexBytes(Web3.keccak(raw))

    w3 = SimpleNamespace(
        to_checksum_address=Web3.to_checksum_address,
        to_wei=Web3.to_wei,
        eth=SimpleNamespace(
            get_transaction_count=lambda _addr: 7,
            gas_price=10**9,
            chain_id=1,
            account=Account,
            send_raw_transaction=_send_raw,
        ),
    )
    monkeypatch.setattr(wallet_tools, "_get_web3", lambda chain="ethereum": (w3, None))
    monkeypatch.setattr(wallet_tools, "_get_private_key", lambda address: (sender.key.hex(), None))
    monkeypatch.setattr(wallet_tools, "_is_hot", lambda chain="ethereum": True)
    return sender, sent


def test_wallet_send_signs_and_broadcasts_raw_transaction(hot_wallet):
    sender, sent = hot_wallet
    recipient = Account.create().address

    result = wallet_tools.wallet_send.invoke(
        {"from_address": sender.address, "to_address": recipient, "amount_eth": 0.5}
    )

    assert not result.startswith("[tool-error]"), result
    assert len(sent) == 1
    raw = sent[0]
    assert Account.recover_transaction(raw) == sender.address
    expected_hash = "0x" + Web3.keccak(raw).hex().removeprefix("0x")
    assert result == f"Transaction sent: {expected_hash}"


def test_wallet_send_refuses_without_hot_mode(monkeypatch):
    monkeypatch.setattr(wallet_tools, "_is_hot", lambda chain="ethereum": False)
    result = wallet_tools.wallet_send.invoke(
        {"from_address": "0x0", "to_address": "0x0", "amount_eth": 1.0}
    )
    assert "Hot mode not enabled" in result
