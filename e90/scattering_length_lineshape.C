// scattering_length_lineshape.C
//
// ROOT6 macro for the scattering-length line shape
//
//   R(E) ∝ | 1 / [1 - i k(E) A0] |^2,
//   A0 = a + i b.
//
// The relative momentum is analytically continued below threshold:
//
//   E >= 0 : k(E) =  sqrt(2 mu E) / (hbar c)
//   E <  0 : k(E) = i sqrt(2 mu |E|) / (hbar c)
//
// Therefore,
//   E >= 0 : R(E) = 1 / [ (1 + k b)^2 + (k a)^2 ]
//   E <  0 : R(E) = 1 / [ (1 + kappa a)^2 + (kappa b)^2 ]
//
// Detector mass resolution is included through a Gaussian convolution:
//
//   R_obs(E) = integral dE' R(E') G(E-E'; sigma_M).
//
// Here E is measured from the two-body threshold, a and b are in fm,
// and k and kappa are in fm^{-1}.
//
// Run with:
//   root -l -q scattering_length_lineshape.C
//
// or interactively:
//   root -l
//   .x scattering_length_lineshape.C
//

#include <TCanvas.h>
#include <TGraph.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TStyle.h>
#include <TAxis.h>
#include <TMath.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace ScatteringLengthModel {

constexpr double kHbarC = 197.3269804; // MeV fm

// -----------------------------------------------------------------------------
// Reduced mass in MeV/c^2.
// Default values correspond approximately to a Sigma-N system.
// Change these masses when applying the same formula to another channel.
// -----------------------------------------------------------------------------
double ReducedMass(double m1 = 1192.642, double m2 = 938.272)
{
    return m1 * m2 / (m1 + m2);
}

// Relative momentum magnitude in fm^{-1}.
double MomentumMagnitude(double E, double mu)
{
    return std::sqrt(2.0 * mu * std::abs(E)) / kHbarC;
}

// Reaction-rate factor R(E), normalized so that R(0) = 1.
double ReactionRate(double E, double a, double b, double mu)
{
    const double q = MomentumMagnitude(E, mu);

    double denominator = 1.0;

    if (E >= 0.0) {
        // k is real:
        // 1 - i k(a+ib) = (1+kb) - i ka
        denominator = std::pow(1.0 + q * b, 2)
                    + std::pow(q * a, 2);
    } else {
        // k = i kappa:
        // 1 - i(i kappa)(a+ib) = (1+kappa a) + i kappa b
        denominator = std::pow(1.0 + q * a, 2)
                    + std::pow(q * b, 2);
    }

    if (denominator <= 0.0)
        return 0.0;

    return 1.0 / denominator;
}

// Gaussian-smeared rate.  The integration extends to +/- 8 sigma, where the
// omitted Gaussian probability is negligible.  Midpoint integration avoids
// giving special weight to the non-analytic threshold point.
double SmearedReactionRate(double E,
                           double a,
                           double b,
                           double mu,
                           double sigmaM,
                           int nIntegrationPoints = 800)
{
    if (sigmaM <= 0.0)
        return ReactionRate(E, a, b, mu);

    const double nSigma = 8.0;
    const double lower = E - nSigma * sigmaM;
    const double upper = E + nSigma * sigmaM;
    const double step = (upper - lower) / nIntegrationPoints;
    const double normalization =
        1.0 / (std::sqrt(2.0 * TMath::Pi()) * sigmaM);

    double integral = 0.0;
    for (int i = 0; i < nIntegrationPoints; ++i) {
        const double Eprime = lower + (i + 0.5) * step;
        const double delta = E - Eprime;
        const double gaussian =
            normalization * std::exp(-0.5 * delta * delta
                                     / (sigmaM * sigmaM));
        integral += ReactionRate(Eprime, a, b, mu) * gaussian;
    }

    return integral * step;
}

TGraph* MakeGraph(double Emin,
                  double Emax,
                  int nPoints,
                  double a,
                  double b,
                  double mu,
                  int color,
                  int lineStyle = 1,
                  int lineWidth = 2)
{
    auto* graph = new TGraph(nPoints);

    for (int i = 0; i < nPoints; ++i) {
        const double E =
            Emin + (Emax - Emin) * static_cast<double>(i)
                   / static_cast<double>(nPoints - 1);

        graph->SetPoint(i, E, ReactionRate(E, a, b, mu));
    }

    graph->SetLineColor(color);
    graph->SetLineStyle(lineStyle);
    graph->SetLineWidth(lineWidth);

    return graph;
}

TGraph* MakeSmearedGraph(double Emin,
                         double Emax,
                         int nPoints,
                         double a,
                         double b,
                         double mu,
                         double sigmaM,
                         int color,
                         int lineStyle = 1,
                         int lineWidth = 2)
{
    auto* graph = new TGraph(nPoints);

    for (int i = 0; i < nPoints; ++i) {
        const double E =
            Emin + (Emax - Emin) * static_cast<double>(i)
                   / static_cast<double>(nPoints - 1);
        graph->SetPoint(
            i, E, SmearedReactionRate(E, a, b, mu, sigmaM)
        );
    }

    graph->SetLineColor(color);
    graph->SetLineStyle(lineStyle);
    graph->SetLineWidth(lineWidth);

    return graph;
}

void SetGraphAxes(TGraph* graph,
                  const char* title,
                  double ymin,
                  double ymax)
{
    graph->SetTitle(title);
    graph->GetXaxis()->SetTitle("E [MeV]");
    graph->GetYaxis()->SetTitle("R(E)");
    //graph->GetXaxis()->CenterTitle();
    //graph->GetYaxis()->CenterTitle();
    graph->GetXaxis()->SetTitleSize(0.050);
    graph->GetYaxis()->SetTitleSize(0.050);
    graph->GetXaxis()->SetLabelSize(0.043);
    graph->GetYaxis()->SetLabelSize(0.043);
    graph->GetYaxis()->SetRangeUser(ymin, ymax);
}

} // namespace ScatteringLengthModel


void scattering_length_lineshape()
{
    using namespace ScatteringLengthModel;

    gStyle->SetOptStat(0);
    gStyle->SetTitleBorderSize(0);
    gStyle->SetTitleFontSize(0.055);
    gStyle->SetPadTickX(1);
    gStyle->SetPadTickY(1);
    gStyle->SetLegendBorderSize(0);

    // -------------------------------------------------------------------------
    // Physical input
    // -------------------------------------------------------------------------
    const double mSigma = 1192.642; // MeV/c^2
    const double mN     = 938.272;  // MeV/c^2
    const double mu     = ReducedMass(mSigma, mN);

    std::cout << "Reduced mass mu = " << mu << " MeV/c^2" << std::endl;

    const double Emin = -10.0;
    const double Emax = +10.0;
    const int nPoints = 2001;

    auto* canvas = new TCanvas(
        "c_scattering_length",
        "Scattering-length line shape",
        1300,
        580
    );

    canvas->Divide(2, 1, 0.015, 0.01);

    // =========================================================================
    // Left panel: b fixed, a varied
    // =========================================================================
    canvas->cd(1);
    gPad->SetLeftMargin(0.13);
    gPad->SetRightMargin(0.04);
    gPad->SetBottomMargin(0.13);
    gPad->SetTopMargin(0.10);

    const double bFixed = 2.0;
    const std::vector<double> aValues = {-3.0, -2.0, -1.0, +1.0};
    const std::vector<int> colorsA = {kBlack, kRed + 1, kGreen + 2, kBlue + 1};

    std::vector<TGraph*> graphsA;
    graphsA.reserve(aValues.size());

    for (std::size_t i = 0; i < aValues.size(); ++i) {
        graphsA.push_back(
            MakeGraph(
                Emin, Emax, nPoints,
                aValues[i], bFixed, mu,
                colorsA[i]
            )
        );
    }

    SetGraphAxes(
        graphsA.front(),
        "",
        0.0,
        3.5
    );

    graphsA.front()->Draw("AL");
    graphsA.front()->GetXaxis()->SetLimits(-10.,10.);
    
    graphsA.front()->GetHistogram()->GetXaxis()->SetRangeUser(-10.,10.);
    for (std::size_t i = 1; i < graphsA.size(); ++i){
      graphsA[i]->Draw("L SAME");
    }

    auto* thresholdLineA = new TLine(0.0, 0.0, 0.0, 3.5);
    thresholdLineA->SetLineStyle(2);
    thresholdLineA->SetLineColor(kGray + 2);
    thresholdLineA->Draw("SAME");

    auto* legendA = new TLegend(0.60, 0.58, 0.96, 0.88);
    legendA->SetTextSize(0.055);
    legendA->SetFillStyle(0);
    legendA->SetBorderSize(0);

    for (std::size_t i = 0; i < graphsA.size(); ++i) {
        legendA->AddEntry(
            graphsA[i],
            Form("a = %+.1f fm", aValues[i]),
            "l"
        );
    }
    legendA->Draw();

    // =========================================================================
    // Right panel: one (a,b) choice, mass resolution varied
    // =========================================================================
    canvas->cd(2);
    gPad->SetLeftMargin(0.13);
    gPad->SetRightMargin(0.04);
    gPad->SetBottomMargin(0.13);
    gPad->SetTopMargin(0.10);

    // Choose one of the a values shown in the left panel.
    const double aSelected = +1.0;
    //const std::vector<double> sigmaValues = {0.4, 1.0, 2.0, 5.0, 10.0};
    const std::vector<double> sigmaValues = {0.4, 1.0, 2.0};
    const std::vector<int> colorsSigma = {kRed + 1, kGreen + 2, kBlue + 1};

    auto* unsmearedGraph = MakeGraph(
        Emin, Emax, nPoints, aSelected, bFixed, mu, kBlack, 1, 2
    );

    std::vector<TGraph*> smearedGraphs;
    smearedGraphs.reserve(sigmaValues.size());
    for (std::size_t i = 0; i < sigmaValues.size(); ++i) {
        smearedGraphs.push_back(
            MakeSmearedGraph(
                Emin, Emax, nPoints,
                aSelected, bFixed, mu, sigmaValues[i],
                colorsSigma[i]
            )
        );
    }

    SetGraphAxes(
        unsmearedGraph,
        "",
        0.2,
        1.2
    );

    unsmearedGraph->Draw("AL");
    unsmearedGraph->GetXaxis()->SetLimits(Emin, Emax);
    //unsmearedGraph->GetYaxis()->SetNdivisions(502, false);
    for (auto* graph : smearedGraphs)
        graph->Draw("L SAME");

    auto* thresholdLineB = new TLine(0.0, 0.2, 0.0, 1.2);
    thresholdLineB->SetLineStyle(2);
    thresholdLineB->SetLineColor(kGray + 2);
    thresholdLineB->Draw("SAME");

    auto* parameterLabel = new TLatex();
    parameterLabel->SetNDC();
    parameterLabel->SetTextColor(kBlack);
    parameterLabel->SetTextSize(0.045);
    parameterLabel->SetTextAlign(13);
    parameterLabel->DrawLatex(
        0.16, 0.2, "a = +1.0 fm, b = 2.0 fm"
    );
    
    auto* legendB = new TLegend(0.57, 0.58, 0.9, 0.88);
    legendB->SetTextSize(0.05);
    legendB->SetFillStyle(0);
    legendB->SetBorderSize(0);

    legendB->AddEntry(unsmearedGraph, "Intrinsic", "l");
    for (std::size_t i = 0; i < smearedGraphs.size(); ++i) {
        legendB->AddEntry(
            smearedGraphs[i],
            Form("#sigma_{M} = %.1f MeV", sigmaValues[i]),
            "l"
        );
    }
    legendB->Draw();

    canvas->Update();
    canvas->SaveAs("scattering_length_lineshape.pdf");
    canvas->SaveAs("scattering_length_lineshape.png");

    // =========================================================================
    // Separate single-panel comparison
    //   b fixed; a = -2 and +1, with two resolutions shown for a = +1
    // =========================================================================
    auto* comparisonCanvas = new TCanvas(
        "c_selected_comparison",
        "Selected line-shape comparison",
        760,
        620
    );
    comparisonCanvas->SetLeftMargin(0.13);
    comparisonCanvas->SetRightMargin(0.04);
    comparisonCanvas->SetBottomMargin(0.13);
    comparisonCanvas->SetTopMargin(0.06);

    auto* graphAMinus2 = MakeGraph(
        Emin, Emax, nPoints, -1.0, bFixed, mu, kBlack, 1, 2
    );
    auto* graphAPlus1 = MakeGraph(
        Emin, Emax, nPoints, +1.0, bFixed, mu, kRed + 1, 1, 2
    );
    auto* graphSigma04 = MakeSmearedGraph(
        Emin, Emax, nPoints,
        +1.0, bFixed, mu, 0.4, kBlue + 1, 2, 3
    );
    auto* graphSigma20 = MakeSmearedGraph(
        Emin, Emax, nPoints,
        +1.0, bFixed, mu, 2.0, kGreen + 2, 2, 2
    );

    SetGraphAxes(graphAMinus2, "", 0., 1.4);
    graphAMinus2->Draw("AL");
    graphAMinus2->GetXaxis()->SetLimits(Emin, Emax);
    graphAPlus1->Draw("L SAME");
    graphSigma04->Draw("L SAME");
    graphSigma20->Draw("L SAME");

    auto* comparisonThreshold = new TLine(0.0, 0., 0.0, 1.4);
    comparisonThreshold->SetLineStyle(9);
    comparisonThreshold->SetLineColor(kGray + 2);
    comparisonThreshold->Draw("SAME");

    auto* comparisonLabel = new TLatex();
    comparisonLabel->SetNDC();
    comparisonLabel->SetTextColor(kBlack);
    comparisonLabel->SetTextSize(0.045);
    comparisonLabel->SetTextAlign(13);
    comparisonLabel->DrawLatex(0.16, 0.91, "b = 2.0 fm");

    auto* comparisonLegend = new TLegend(0.56, 0.65, 0.9, 0.91);
    comparisonLegend->SetTextSize(0.035);
    comparisonLegend->SetFillStyle(0);
    comparisonLegend->SetBorderSize(0);
    comparisonLegend->AddEntry(
        graphAMinus2, "a = -1.0 fm (Intrinsic)", "l"
    );
    comparisonLegend->AddEntry(
        graphAPlus1, "a = +1.0 fm (Intrinsic)", "l"
    );
    comparisonLegend->AddEntry(
        graphSigma04, "a = +1.0 fm, #sigma_{M} = 0.4 MeV", "l"
    );
    comparisonLegend->AddEntry(
        graphSigma20, "a = +1.0 fm, #sigma_{M} = 2.0 MeV", "l"
    );
    comparisonLegend->Draw();

    comparisonCanvas->Update();
    comparisonCanvas->SaveAs("selected_lineshape_comparison.pdf");
    comparisonCanvas->SaveAs("selected_lineshape_comparison.png");
}
