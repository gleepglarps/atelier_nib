import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import atelier_agent.cog as cog
from atelier_agent.store import Store

GUILD = 1
ALICE = 111
BOB = 222


def _not_found() -> discord.HTTPException:
    return discord.HTTPException(MagicMock(status=404, reason="gone"), "unknown message")


class AgentMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(os.path.join(tmp.name, "atelier.sqlite"))
        self.addCleanup(self.store._db.close)
        for name, value in (("store", self.store), ("_guild_id", GUILD)):
            patcher = patch.object(cog, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _save(self, content: str, author_id: int | None = ALICE, guild_id: int = GUILD) -> int:
        with self.store._db:
            cur = self.store._db.execute(
                "INSERT INTO memories(guild_id, author_id, content, created_at) VALUES (?, ?, ?, ?)",
                (guild_id, author_id, content, 1_700_000_000),
            )
        return cur.lastrowid

    def _interaction(self, user_id: int = ALICE):
        return SimpleNamespace(
            user=SimpleNamespace(id=user_id),
            response=SimpleNamespace(edit_message=AsyncMock(), send_message=AsyncMock()),
            edit_original_response=AsyncMock(),
        )

    def _view(self) -> cog._MemoryView:
        return cog._MemoryView(ALICE, self._interaction())

    @staticmethod
    def _buttons(view) -> dict:
        return {item.label: item for item in view.children}

    @staticmethod
    def _shown(embed) -> list[str]:
        return [field.name for field in embed.fields]

    def test_store_lists_only_own_memories_newest_first(self):
        first = self._save("one")
        self._save("bob", BOB)
        self._save("server", None)
        self._save("elsewhere", guild_id=2)
        second = self._save("two")
        self.assertEqual([m.id for m in self.store.memories_about(GUILD, ALICE)], [second, first])

    def test_store_forget_needs_matching_owner_and_guild(self):
        mine = self._save("likes rust")
        server = self._save("server", None)
        self.assertFalse(self.store.forget(mine, GUILD, BOB))
        self.assertFalse(self.store.forget(mine, 2, ALICE))
        self.assertFalse(self.store.forget(server, GUILD, ALICE))
        self.assertTrue(self.store.forget(mine, GUILD, ALICE))
        self.assertFalse(self.store.forget(mine, GUILD, ALICE))
        left = self.store._db.execute("SELECT id FROM memories").fetchall()
        self.assertEqual(left, [(server,)])
        hits = self.store._db.execute("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'rust'").fetchall()
        self.assertEqual(hits, [])

    async def test_page_shows_id_date_and_text(self):
        mid = self._save("likes *rust*")
        view = self._view()
        embed = view.render()["embed"]
        self.assertEqual(embed.fields[0].name, f"#{mid}")
        self.assertEqual(embed.fields[0].value, "<t:1700000000:D>\nlikes \\*rust\\*")
        self.assertEqual(list(self._buttons(view)), [f"delete #{mid}"])

    async def test_pages_of_five(self):
        ids = [self._save(f"fact {i}") for i in range(7)][::-1]
        view = self._view()
        self.assertEqual(self._shown(view.render()["embed"]), [f"#{i}" for i in ids[:5]])
        buttons = self._buttons(view)
        self.assertTrue(buttons["newer"].disabled)
        interaction = self._interaction()
        await buttons["older"].callback(interaction)
        embed = interaction.response.edit_message.await_args.kwargs["embed"]
        self.assertEqual(self._shown(embed), [f"#{i}" for i in ids[5:]])
        self.assertTrue(self._buttons(view)["older"].disabled)
        self.assertFalse(self._buttons(view)["newer"].disabled)

    async def test_full_page_of_long_notes_fits_discord_limits(self):
        for _ in range(6):
            self._save("*" * 5000)
        embed = self._view().render()["embed"]
        self.assertTrue(all(len(f.value) <= 1024 for f in embed.fields))
        self.assertLessEqual(len(embed), 6000)

    async def test_delete_refreshes_and_steps_back_from_an_emptied_page(self):
        ids = [self._save(f"fact {i}") for i in range(6)]
        view = self._view()
        view.page = 1
        view.render()
        interaction = self._interaction()
        await self._buttons(view)[f"delete #{ids[0]}"].callback(interaction)
        embed = interaction.response.edit_message.await_args.kwargs["embed"]
        self.assertEqual(self._shown(embed), [f"#{i}" for i in ids[:0:-1]])
        self.assertNotIn("older", self._buttons(view))

    async def test_deleting_the_last_one_shows_empty_and_never_repeats_the_text(self):
        mid = self._save("a secret")
        view = self._view()
        view.render()
        interaction = self._interaction()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            await self._buttons(view)[f"delete #{mid}"].callback(interaction)
        interaction.response.edit_message.assert_awaited_once_with(content=cog.NO_MEMORIES, embed=None, view=None)
        interaction.response.send_message.assert_not_awaited()
        self.assertEqual(out.getvalue(), "")

    async def test_only_the_owner_passes_the_check(self):
        view = self._view()
        self.assertTrue(await view.interaction_check(self._interaction()))
        other = self._interaction(BOB)
        self.assertFalse(await view.interaction_check(other))
        self.assertTrue(other.response.send_message.await_args.kwargs["ephemeral"])

    async def test_delete_is_still_scoped_to_the_clicker_without_the_check(self):
        mid = self._save("mine")
        view = self._view()
        view.render()
        await self._buttons(view)[f"delete #{mid}"].callback(self._interaction(BOB))
        self.assertEqual(len(self.store.memories_about(GUILD, ALICE)), 1)

    async def test_timeout_disables_buttons(self):
        self._save("fact")
        view = self._view()
        view.render()
        view.interaction.edit_original_response.side_effect = _not_found()
        await view.on_timeout()
        self.assertTrue(all(item.disabled for item in view.children))
        view.interaction.edit_original_response.assert_awaited_once_with(view=view)

    async def test_command_is_registered_and_ephemeral(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"ATELIER_GUILD_ID": str(GUILD)}),
            patch.object(cog, "_data_dir", return_value=Path(tmp)),
            patch.object(cog, "runtime", None),
            patch.object(cog, "_bot", None),
        ):
            bot = discord.Bot()
            cog.setup(bot)
            cog.store._db.close()
        cog.store = self.store
        agent = next(c for c in bot.pending_application_commands if c.name == "agent")
        command = next(c for c in agent.subcommands if c.name == "memory")

        ctx = SimpleNamespace(
            author=SimpleNamespace(id=ALICE), interaction=self._interaction(), respond=AsyncMock()
        )
        await command.callback(ctx)
        ctx.respond.assert_awaited_once_with(content="nothing saved about you yet", ephemeral=True)

        self._save("fact")
        ctx.respond.reset_mock()
        await command.callback(ctx)
        kwargs = ctx.respond.await_args.kwargs
        self.assertTrue(kwargs["ephemeral"])
        self.assertEqual(len(kwargs["embed"].fields), 1)
        self.assertIsInstance(kwargs["view"], cog._MemoryView)


if __name__ == "__main__":
    unittest.main()
