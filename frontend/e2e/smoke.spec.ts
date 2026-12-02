import { expect, test } from "@playwright/test";

test("dashboard loads end-to-end against docker compose", async ({ page }) => {
  await page.goto("/");

  await expect(
    page.getByRole("heading", { name: "ServeBeforeSpoil Dispatch Dashboard" })
  ).toBeVisible();
  await expect(page.getByText(/Simulated scenario/i)).toBeVisible();

  await expect(page.getByText("Perishables Saved %", { exact: true })).toBeVisible();
  await expect(page.getByText("Spoiled Count", { exact: true })).toBeVisible();
  await expect(page.getByText("Orders Served %", { exact: true })).toBeVisible();
  await expect(page.getByText("Mean Volunteer km", { exact: true })).toBeVisible();
  await expect(page.getByText("Slot Utilisation", { exact: true })).toBeVisible();
  await expect(page.getByText("Mean Freshness", { exact: true })).toBeVisible();

  await expect(
    page.getByRole("heading", { name: /Volunteer Shift & Slot Dispatch Timeline/i })
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: /Evaluation & Trade-Off Analysis/i })
  ).toBeVisible();

  // Keyboard-accessible table selection opens explanation panel
  const explainBtn = page.getByRole("button", { name: /Explain Order #/i }).first();
  await explainBtn.click();
  await expect(page.getByRole("region", { name: "Explanation summary" })).toBeVisible();
});
