"""Re-export of the card↔slot mapping (`tichu_training.cards.slots`), for the
many importers of `tichu_training.card_slots`."""

from tichu_training.cards.slots import (  # noqa: F401
    CARD_SLOTS,
    card_slot,
    slot_to_card,
)

__all__ = ["CARD_SLOTS", "card_slot", "slot_to_card"]
