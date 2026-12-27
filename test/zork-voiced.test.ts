import { describe, it, after } from "node:test";
import assert from "node:assert/strict";
import { cleanSpeechText, estimateSpeechDurationMs } from "../src/local-voice.js";
import { evaluateBadPlayPenalty, zorkPlayer } from "../src/games/zork-player.js";
import { arenaPlayer } from "../src/games/arena-player.js";
import { assembleSystemPrompt, discoverExtensions, loadRuntimeBoot } from "../src/boot/system-prompt.js";

describe("Kindera system prompt & MIT Zork I voiced integration", () => {
  after(() => {
    zorkPlayer.shutdown();
    arenaPlayer.shutdown();
  });

  it("sets Lily's system prompt strictly to 'You are Lily, you like to play.'", () => {
    const runtime = loadRuntimeBoot();
    const extensions = discoverExtensions([]);
    const assembled = assembleSystemPrompt({ runtime, extensions, role: [] });
    assert.equal(assembled, "You are Lily, you like to play.");
  });

  it("cleans micro-expression tags and estimates speech pacing", () => {
    assert.equal(
      cleanSpeechText("Hello! \\e[joy7] Let's *open* the `mailbox`!"),
      "Hello! Let's open the mailbox!",
    );
    assert.ok(estimateSpeechDurationMs("Let's open the mailbox!") >= 1050);
  });

  it("boots MIT Zork I at West of House and reaches Kitchen for +10 points with Z-machine RAM inspection", async () => {
    process.env.KINDERA_MUTE = "1";
    const boot = await zorkPlayer.reset();
    assert.equal(boot.active, true);
    assert.equal(boot.room, "West of House");
    assert.equal(boot.score, 0);
    assert.ok(boot.candidates.includes("open mailbox"));
    assert.ok(boot.roomObjects.some((o) => o.includes("mailbox")));

    await zorkPlayer.step("!open mailbox");
    await zorkPlayer.step("!take leaflet");
    await zorkPlayer.step("!go north");
    await zorkPlayer.step("!go east");
    await zorkPlayer.step("!open window");
    const kitchen = await zorkPlayer.step("!enter window");
    assert.equal(kitchen.room, "Kitchen");
    assert.equal(kitchen.score, 10);
    assert.ok(kitchen.inventory.some((o) => o.includes("leaflet")));
    const last = kitchen.entries[kitchen.entries.length - 1];
    assert.equal(last?.scoreDelta, 10);

    // Verify small negative penalty on blocked / bad play ("open door" on boarded front door -> -1 pt)
    const bad = evaluateBadPlayPenalty({
      command: "open door",
      zorkText: "The door cannot be opened. You can't go that way.",
      prevRoom: "West of House",
      newRoom: "West of House",
      prevInventory: [],
      newInventory: [],
      recentCommands: [],
      recentRooms: ["West of House"],
    });
    assert.equal(bad.penalty, -2);
  });

  it("zips 10 multi-turn MIT TextArena games headlessly at >100 games/sec and steps voiced turns", async () => {
    process.env.KINDERA_MUTE = "1";
    const zipped = await arenaPlayer.turboZip(10, "truth_and_deception", false);
    assert.equal(zipped.gameKind, "arena");
    assert.equal(zipped.stats.episodes_zipped >= 10, true);
    assert.equal(zipped.stats.last_batch_games_per_sec > 100, true);

    const neg = await arenaPlayer.turboZip(10, "simple_negotiation", false);
    assert.equal(neg.gameKey, "simple_negotiation");
    assert.equal(neg.stats.episodes_zipped >= 10, true);

    // Verify our own zero-distillation Menagerie games (including Synonyms & Antonyms) + Zork I Turbo Zip!
    for (const customKey of ["charades_nav", "courtroom_trial", "pocket_clue", "synonyms_antonyms"] as const) {
      const customSnap = await arenaPlayer.turboZip(10, customKey, false);
      assert.equal(customSnap.gameKey, customKey);
      assert.ok(customSnap.stats.last_batch_games_per_sec > 200);
    }

    const zorkZipped = await zorkPlayer.turboZip(20, false);
    assert.equal(zorkZipped.active, true);
    assert.ok(zorkZipped.moves >= 20);
    assert.ok(zorkZipped.lastTurboSummary?.includes("Zipped 20 Zork moves"));
  });
});
