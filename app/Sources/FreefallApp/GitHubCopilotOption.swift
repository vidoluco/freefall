import Foundation
import FreefallClient
import FreefallCore
import SwiftUI

/// Copilot supplies the planner model; Freefall still runs its own tools.
/// Authentication belongs to Copilot CLI, never to an API-key field in the app.
enum GitHubCopilot {
    static let providerName = "GitHub Copilot"
    static let installURL = URL(string: "https://github.com/github/copilot-cli#installation")!
    static let explainer = "Uses your Copilot CLI sign-in on this Mac. To change accounts, run copilot login, then click Check again."
    static let privacy = "The CLI lists models without sending a prompt or screenshot. When you run a task, your request and screenshots go to GitHub Copilot."

    struct Model: Decodable, Identifiable, Equatable, Sendable {
        let id: String
        let name: String
    }

    struct Catalog: Equatable, Sendable {
        let signIn: SignIn
        var login = ""
        var models: [Model] = []
    }

    enum SignIn: Equatable, Sendable {
        case unchecked, checking, signedIn, signedOut, missing, unknown, brainUnavailable, catalogError

        var summary: String {
            switch self {
            case .unchecked: return "Copilot sign-in not checked"
            case .checking: return "Checking GitHub Copilot…"
            case .signedIn: return "GitHub Copilot: signed in on this Mac"
            case .signedOut: return "GitHub Copilot: not signed in"
            case .missing: return "GitHub Copilot CLI not found"
            case .unknown: return "Could not verify GitHub Copilot sign-in"
            case .catalogError: return "Signed in, but could not load Copilot models"
            case .brainUnavailable: return "The Freefall brain is not installed"
            }
        }

        var help: String? {
            switch self {
            case .signedOut:
                return "Run copilot login in Terminal, then choose Check again. No API key is needed."
            case .missing:
                return "Install GitHub Copilot CLI, run copilot login in Terminal, then choose Check again."
            case .unknown:
                return "Run copilot login in Terminal, then choose Check again. If it still cannot check, update Freefall and Copilot CLI."
            case .catalogError:
                return "Check your network and Copilot access, then choose Check again."
            case .brainUnavailable:
                return BrainLaunch.notInstalledMessage + " Then choose Check again."
            case .unchecked, .checking, .signedIn:
                return nil
            }
        }
    }

    static func decode(exitCode: Int32, output: String) -> Catalog {
        struct Response: Decodable {
            let vendor, status, login: String
            let models: [Model]
        }
        guard let response = try? JSONDecoder().decode(Response.self, from: Data(output.utf8)),
              response.vendor == "github-copilot" else { return Catalog(signIn: .unknown) }
        switch (exitCode, response.status) {
        case (0, "signed-in"):
            return Catalog(signIn: .signedIn, login: response.login, models: response.models)
        case (1, "signed-out"): return Catalog(signIn: .signedOut)
        case (1, "missing"): return Catalog(signIn: .missing)
        case (1, "catalog-error"): return Catalog(signIn: .catalogError, login: response.login)
        default: return Catalog(signIn: .unknown)
        }
    }

    static func check(tool: ([String]) throws -> BrainLaunch.Command,
                      environment: [String: String], home: String, timeout: TimeInterval = 18) -> Catalog {
        let command: BrainLaunch.Command
        do { command = try tool(["models", "--provider", "github-copilot", "--vision", "--json"]) }
        catch { return Catalog(signIn: .brainUnavailable) }
        guard let result = CLIProbe.run(command.executable, command.arguments, environment: environment,
                                        directory: home, timeout: timeout, mergeStderr: false)
        else { return Catalog(signIn: .unknown) }
        return decode(exitCode: result.exitCode, output: result.output)
    }
}

extension AppState {
    var copilotSummary: String {
        copilot.login.isEmpty ? copilot.signIn.summary : "\(copilot.signIn.summary) · @\(copilot.login)"
    }

    var selectedCopilotModel: GitHubCopilot.Model? { copilot.models.first { $0.id == model } }

    func selectCopilotModel(_ id: String) {
        guard provider == GitHubCopilot.providerName, id != model,
              copilot.models.contains(where: { $0.id == id }) else { return }
        model = id
        applyBrainSettings()
    }

    /// Checking never switches the user's account or selects a model for them.
    func checkGitHubCopilot() {
        guard copilot.signIn != .checking else { return }
        copilot = .init(signIn: .checking)
        let tool = copilotStatusTool
        let environment = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let result = GitHubCopilot.check(tool: tool, environment: environment, home: home)
            DispatchQueue.main.async { self?.copilot = result }
        }
    }
}

struct CopilotModelPicker: View {
    @ObservedObject var state: AppState
    @Environment(\.onboardingStatic) private var isStatic

    var body: some View {
        let selected = state.selectedCopilotModel
        let models = state.copilot.models
        let prompt = state.copilot.signIn == .checking ? "Loading models…" : "Choose a model…"
        VStack(alignment: .leading, spacing: 4) {
            Group {
                if isStatic {
                    OBFieldLook(text: selected?.name ?? prompt, placeholder: selected == nil, menu: true)
                } else {
                    Picker("Copilot model", selection: Binding(get: { selected?.id ?? "" }, set: state.selectCopilotModel)) {
                        Text(prompt).tag("").disabled(true)
                        ForEach(models) { model in Text(model.name).tag(model.id) }
                    }
                    .labelsHidden().pickerStyle(.menu).disabled(models.isEmpty)
                }
            }
            .frame(width: 240)
            .obControl("Copilot model", hint: "Choose a model that accepts screenshots from your Copilot account")
            if state.copilot.signIn == .signedIn && models.isEmpty {
                Text("No models on this account accept screenshots.").font(.caption)
            } else if state.copilot.signIn == .signedIn && selected == nil && !state.model.isEmpty {
                Text("Saved model unavailable. Choose another model.").font(.caption)
            }
        }
    }
}

struct GitHubCopilotRow: View {
    @ObservedObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(GitHubCopilot.providerName).font(T.body)
                Spacer()
                if state.provider == GitHubCopilot.providerName {
                    Label("Selected", systemImage: "checkmark.circle.fill").font(T.callout).foregroundStyle(P.landed)
                } else {
                    Button("Use GitHub Copilot") { state.chooseModel(GitHubCopilot.providerName) }
                        .disabled(state.copilot.signIn != .signedIn)
                }
            }
            Text(GitHubCopilot.explainer).font(T.callout).foregroundStyle(P.ink2)
                .fixedSize(horizontal: false, vertical: true)
            HStack(alignment: .firstTextBaseline) {
                Text(state.copilotSummary).font(T.callout).foregroundStyle(P.ink2)
                Spacer()
                Button("Check again") { state.checkGitHubCopilot() }
                    .buttonStyle(LinkButton()).disabled(state.copilot.signIn == .checking)
                    .accessibilityLabel("Check GitHub Copilot again")
                    .accessibilityHint("Checks sign-in without changing your chosen model")
            }
            if let help = state.copilot.signIn.help {
                Text(help).font(T.callout).foregroundStyle(P.ink2).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if state.copilot.signIn == .missing {
                Link("Install Copilot CLI", destination: GitHubCopilot.installURL).font(T.callout)
            }
            Text(GitHubCopilot.privacy).font(T.caption).foregroundStyle(P.ink2)
                .fixedSize(horizontal: false, vertical: true)
        }
        .onAppear { if state.copilot.signIn == .unchecked { state.checkGitHubCopilot() } }
    }
}
