import Foundation
@testable import FreefallCore
import Testing
@testable import FreefallApp

private let catalogOutput = #"{"vendor":"github-copilot","status":"signed-in","login":"example","models":[{"id":"first","name":"First"},{"id":"custom-copilot-model","name":"Second"}]}"#
private let signedOutOutput = #"{"vendor":"github-copilot","status":"signed-out","login":"","models":[]}"#

@Suite struct GitHubCopilotStatusTests {
    @Test func malformedOrFailedCatalogCannotLookSignedIn() {
        #expect(GitHubCopilot.decode(exitCode: 1, output: catalogOutput).signIn == .unknown)
        #expect(GitHubCopilot.decode(exitCode: 0, output: catalogOutput + "private detail").signIn == .unknown)
        #expect(GitHubCopilot.decode(exitCode: 1, output: signedOutOutput).signIn == .signedOut)
    }

    @Test func checksTheBrainCommandWithoutSurfacingDiagnostics() {
        let result = GitHubCopilot.check(tool: { arguments in
            #expect(arguments == ["models", "--provider", "github-copilot", "--vision", "--json"])
            return BrainLaunch.Command(executable: "/bin/sh", arguments: ["-c",
                "echo 'private diagnostic' >&2; echo '\(catalogOutput)'"])
        }, environment: [:], home: FileManager.default.temporaryDirectory.path)
        #expect(result.signIn == .signedIn && result.login == "example")
        #expect(result.models.map(\.name) == ["First", "Second"])
    }

    @Test func failuresNeverLookSignedInAndAStalledCheckEnds() {
        let home = FileManager.default.temporaryDirectory.path
        let missingBrain = GitHubCopilot.check(tool: { _ in throw CocoaError(.fileNoSuchFile) },
                                               environment: [:], home: home)
        #expect(missingBrain.signIn == .brainUnavailable)
        let failed = GitHubCopilot.check(tool: { _ in
            BrainLaunch.Command(executable: "/bin/sh", arguments: ["-c", "printf 'signed-in\\n'; exit 1"])
        }, environment: [:], home: home)
        #expect(failed.signIn == .unknown)
        let stalled = GitHubCopilot.check(tool: { _ in
            BrainLaunch.Command(executable: "/bin/sleep", arguments: ["30"])
        }, environment: [:], home: home, timeout: 0.05)
        #expect(stalled.signIn == .unknown)
        #expect(GitHubCopilot.SignIn.signedOut.help?.contains("copilot login") == true)
        #expect(GitHubCopilot.SignIn.missing.help?.contains("Install GitHub Copilot CLI") == true)
        #expect(GitHubCopilot.SignIn.unknown.help?.contains("Check again") == true)
    }
}

@MainActor
@Suite struct GitHubCopilotModelTests {
    let suite = "ai.freefall.copilot-tests.\(UUID().uuidString)"

    private func store() -> UserDefaults { UserDefaults(suiteName: suite)! }

    private func state(_ store: UserDefaults) -> AppState {
        let s = AppState(store: store)
        s.keyIsSaved = { _ in false }
        s.chatgptSignIn = .missing
        s.agentAccounts = [.codex: .missing, .claude: .missing, .antigravity: .missing]
        return s
    }

    private func finishCheck(_ state: AppState) async throws {
        for _ in 0..<200 where state.copilot.signIn == .checking {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        #expect(state.copilot.signIn != .checking)
    }

    @Test func signedInAndSignedOutRechecksDoNotSwitchOrRestartTheModel() async throws {
        let defaults = store()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set("Demo", forKey: "provider")
        defaults.set("demo", forKey: "model")
        let s = state(defaults)
        var applied = 0
        s.applyBrainSettings = { applied += 1 }
        s.copilotStatusTool = { _ in
            BrainLaunch.Command(executable: "/bin/echo", arguments: [catalogOutput])
        }
        s.checkGitHubCopilot()
        #expect(s.copilot.signIn == .checking)
        s.checkGitHubCopilot() // an in-flight recheck is ignored
        try await finishCheck(s)
        #expect(s.copilot.signIn == .signedIn)
        #expect(s.provider == "Demo" && s.model == "demo")
        #expect(applied == 0)
        #expect(s.session == nil)

        s.chooseModel(GitHubCopilot.providerName)
        s.model = "custom-copilot-model"
        #expect(applied == 1)
        s.copilotStatusTool = { _ in
            BrainLaunch.Command(executable: "/bin/sh", arguments: ["-c", "echo '\(signedOutOutput)'; exit 1"])
        }
        s.checkGitHubCopilot()
        try await finishCheck(s)
        #expect(s.copilot.signIn == .signedOut)
        #expect(s.provider == GitHubCopilot.providerName && s.model == "custom-copilot-model")
        #expect(applied == 1)
        #expect(s.session == nil)
        #expect(defaults.string(forKey: "provider") == GitHubCopilot.providerName)
    }

    @Test func customModelsSurviveSwitchingRelaunchAndChatGPTToggle() {
        let defaults = store()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set("OpenAI", forKey: "provider")
        defaults.set("saved-openai-model", forKey: "model")
        let s = state(defaults)
        var applied = 0
        s.applyBrainSettings = { applied += 1 }
        s.chooseModel(GitHubCopilot.providerName)
        s.copilot = GitHubCopilot.decode(exitCode: 0, output: catalogOutput)
        #expect(s.model.isEmpty && s.selectedCopilotModel == nil)
        #expect(s.copilotSummary.contains("@example"))
        s.selectCopilotModel("not-available")
        #expect(s.model.isEmpty && applied == 1)
        s.selectCopilotModel("custom-copilot-model")
        #expect(s.selectedCopilotModel?.name == "Second")
        s.selectCopilotModel("custom-copilot-model")
        s.chooseModel("OpenAI")
        #expect(s.model == "saved-openai-model")
        #expect(applied == 3)

        let relaunched = state(defaults)
        relaunched.applyBrainSettings = { applied += 1 }
        relaunched.chooseModel(GitHubCopilot.providerName)
        #expect(relaunched.model == "custom-copilot-model")
        #expect(relaunched.providerSpec == "github-copilot:custom-copilot-model")
        relaunched.chooseModel(GitHubCopilot.providerName)
        #expect(applied == 4)
        relaunched.setUseChatGPTPlan(true)
        #expect(relaunched.provider == ChatGPTPlan.providerName)
        relaunched.setUseChatGPTPlan(false)
        #expect(relaunched.provider == GitHubCopilot.providerName)
        #expect(relaunched.model == "custom-copilot-model")
        #expect(applied == 6)
        #expect(state(defaults).providerSpec == "github-copilot:custom-copilot-model")
    }

    @Test func choosingAModelResumesAConnectionWaitingForSelection() {
        let defaults = store()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(GitHubCopilot.providerName, forKey: "provider")
        let s = state(defaults)
        s.copilot = GitHubCopilot.decode(exitCode: 0, output: catalogOutput)
        s.consent.accept(s.recipients(includeLive: false))
        var started: [String] = []
        s.ensureBrain = { [weak s] _, _ in started.append(s?.providerSpec ?? "") }
        s.connect()
        #expect(started.isEmpty)
        s.selectCopilotModel("custom-copilot-model")
        #expect(started == ["github-copilot:custom-copilot-model"])
    }

    @Test func aMissingOrStaleModelNeedsAnExplicitChoice() {
        let defaults = store()
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(GitHubCopilot.providerName, forKey: "provider")
        let s = state(defaults)
        s.copilot = GitHubCopilot.decode(exitCode: 0, output: catalogOutput)
        let page = OnboardingView(state: s, flow: .walked(to: .agent))
        #expect(s.model.isEmpty && !page.primaryEnabled)
        s.model = "retired"
        #expect(s.selectedCopilotModel == nil && !page.primaryEnabled)
        s.selectCopilotModel("first")
        #expect(s.providerSpec == "github-copilot:first" && page.primaryEnabled)
        s.copilot = .init(signIn: .signedIn)
        #expect(!page.primaryEnabled && s.model == "first")
    }

    @Test func onboardingOffersCopilotWithoutAKeyAndKeepsItsSetupErrorVisible() async {
        let defaults = store()
        defer { defaults.removePersistentDomain(forName: suite) }
        let s = state(defaults)
        s.copilot = GitHubCopilot.decode(exitCode: 0, output: catalogOutput)
        var labels = await spoken(.agent, s).map(\.label)
        #expect(labels.contains("Use GitHub Copilot"))
        #expect(labels.contains("Check GitHub Copilot again"))
        #expect(!labels.contains("OpenAI API key"))

        s.chooseModel(GitHubCopilot.providerName)
        s.copilot = .init(signIn: .signedOut)
        labels = await spoken(.agent, s).map(\.label)
        #expect(labels.contains("GitHub Copilot: selected"))
        #expect(labels.contains("Copilot model"))
        #expect(labels.contains { $0.contains("copilot login") })
        #expect(!labels.contains { $0.hasSuffix("API key") })
        #expect(s.provider == GitHubCopilot.providerName)
    }
}
