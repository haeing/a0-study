#include <TCanvas.h>
#include <TColor.h>
#include <TGraph.h>
#include <TLegend.h>
#include <TLine.h>
#include <TLatex.h>
#include <TStyle.h>
#include <TString.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace FlatteResolution {

using cd = std::complex<double>;

constexpr double kMpi  = 0.13957039; // GeV
constexpr double kMeta = 0.547862;   // GeV
constexpr double kKch  = 0.493677;   // GeV
constexpr double kK0   = 0.497611;   // GeV
constexpr double kMK   = 0.5 * (kKch + kK0);
constexpr double kKKThreshold = 2.0 * kMK;

constexpr double kPoleReMeV = 989.0;
constexpr double kPoleImMeV = -40.0;
constexpr double kRatio = 1.05; // g_KK^2 / g_etapi^2

constexpr double kMMin = 0.88; // GeV; extended to avoid convolution edge loss
constexpr double kMMax = 1.10; // GeV
constexpr int kNMass = 4401;   // 0.05 MeV step

const std::vector<double> kSigmaMeV = {0.0, 2.0, 5.0, 10.0};

struct Parameters {
  double mBare = 0.0;
  double gEtaSq = 0.0;
  double gKKSq = 0.0;
  bool valid = false;
};

struct Metrics {
  double peakMeV = std::numeric_limits<double>::quiet_NaN();
  double fwhmMeV = std::numeric_limits<double>::quiet_NaN();
  double maximum = 0.0;
};

cd Rho(const cd& s, double m1, double m2)
{
  const double sp = (m1 + m2) * (m1 + m2);
  const double sm = (m1 - m2) * (m1 - m2);
  return std::sqrt((cd(1.0, 0.0) - sp / s) *
                   (cd(1.0, 0.0) - sm / s));
}

double RhoPhysical(double m, double m1, double m2)
{
  if (m <= m1 + m2) return 0.0;
  const double s = m * m;
  const double sp = (m1 + m2) * (m1 + m2);
  const double sm = (m1 - m2) * (m1 - m2);
  const double x = (1.0 - sp / s) * (1.0 - sm / s);
  return x > 0.0 ? std::sqrt(x) : 0.0;
}

Parameters SolveBuggCentral()
{
  Parameters p;
  const cd ePole(kPoleReMeV / 1000.0, kPoleImMeV / 1000.0);
  const cd sPole = ePole * ePole;

  // Dominant sheet-II convention used in the preceding fixed-pole macro.
  const cd rhoEtaII = +Rho(sPole, kMeta, kMpi);
  const cd rhoKKII  = -Rho(sPole, kMK, kMK);
  const cd c = cd(0.0, 1.0) * (rhoEtaII + kRatio * rhoKKII);

  if (std::abs(c.imag()) < 1.0e-14) return p;

  p.gEtaSq = -sPole.imag() / c.imag();
  p.gKKSq  = kRatio * p.gEtaSq;
  const cd m2 = sPole + p.gEtaSq * c;

  if (p.gEtaSq <= 0.0 || p.gKKSq <= 0.0 || m2.real() <= 0.0) return p;
  if (std::abs(m2.imag()) > 1.0e-7) return p;

  p.mBare = std::sqrt(m2.real());
  p.valid = true;
  return p;
}

cd DenominatorPhysical(double m, const Parameters& p)
{
  const cd s(m * m, 1.0e-12);
  return cd(p.mBare * p.mBare, 0.0) - s
       - cd(0.0, 1.0) *
         (p.gEtaSq * Rho(s, kMeta, kMpi) + p.gKKSq * Rho(s, kMK, kMK));
}

double DSigmaDm(double m, const Parameters& p)
{
  if (!p.valid) return 0.0;
  const cd d = DenominatorPhysical(m, p);
  const double den = std::norm(d);
  if (den <= 0.0) return 0.0;
  return 2.0 * m * p.gEtaSq * RhoPhysical(m, kMeta, kMpi) / den;
}

std::vector<double> MakeMassGrid()
{
  std::vector<double> m(kNMass);
  for (int i = 0; i < kNMass; ++i)
    m[i] = kMMin + (kMMax - kMMin) * i / (kNMass - 1.0);
  return m;
}

std::vector<double> MakeTrueShape(const Parameters& p,
                                  const std::vector<double>& m)
{
  std::vector<double> y(m.size(), 0.0);
  for (std::size_t i = 0; i < m.size(); ++i) y[i] = DSigmaDm(m[i], p);
  return y;
}

// Gaussian convolution in mass:
// f_obs(M) = integral dM' f_true(M') G(M-M'; sigma_M).
// Kernel is truncated at +/- 6 sigma and discretely renormalized at each M,
// which also protects the plotted range from tiny finite-grid normalization loss.
std::vector<double> GaussianConvolution(const std::vector<double>& m,
                                        const std::vector<double>& y,
                                        double sigmaMeV)
{
  if (sigmaMeV <= 0.0) return y;

  const double sigma = sigmaMeV / 1000.0;
  const double dm = m[1] - m[0];
  const int nHalf = static_cast<int>(std::ceil(6.0 * sigma / dm));

  std::vector<double> out(y.size(), 0.0);
  for (int i = 0; i < static_cast<int>(y.size()); ++i) {
    double sum = 0.0;
    double norm = 0.0;
    const int jLo = std::max(0, i - nHalf);
    const int jHi = std::min(static_cast<int>(y.size()) - 1, i + nHalf);
    for (int j = jLo; j <= jHi; ++j) {
      const double z = (m[i] - m[j]) / sigma;
      const double w = std::exp(-0.5 * z * z);
      sum += y[j] * w;
      norm += w;
    }
    out[i] = norm > 0.0 ? sum / norm : 0.0;
  }
  return out;
}

double Crossing(double x1, double y1, double x2, double y2, double target)
{
  if (std::abs(y2 - y1) < 1.0e-15) return 0.5 * (x1 + x2);
  return x1 + (target - y1) * (x2 - x1) / (y2 - y1);
}

Metrics GetMetrics(const std::vector<double>& m, const std::vector<double>& y)
{
  Metrics out;
  const auto it = std::max_element(y.begin(), y.end());
  if (it == y.end() || *it <= 0.0) return out;

  const int iMax = static_cast<int>(std::distance(y.begin(), it));
  out.maximum = *it;
  out.peakMeV = 1000.0 * m[iMax];
  const double half = 0.5 * out.maximum;

  double left = std::numeric_limits<double>::quiet_NaN();
  double right = std::numeric_limits<double>::quiet_NaN();

  for (int i = iMax; i > 0; --i) {
    if (y[i - 1] <= half && y[i] >= half) {
      left = Crossing(m[i - 1], y[i - 1], m[i], y[i], half);
      break;
    }
  }
  for (int i = iMax; i < static_cast<int>(y.size()) - 1; ++i) {
    if (y[i] >= half && y[i + 1] <= half) {
      right = Crossing(m[i], y[i], m[i + 1], y[i + 1], half);
      break;
    }
  }

  if (std::isfinite(left) && std::isfinite(right))
    out.fwhmMeV = 1000.0 * (right - left);
  return out;
}

TGraph* MakeGraph(const std::vector<double>& m,
                  const std::vector<double>& y,
                  bool normalize,
                  const char* name)
{
  TGraph* g = new TGraph(static_cast<int>(m.size()));
  g->SetName(name);
  double scale = 1.0;
  if (normalize) {
    const double ymax = *std::max_element(y.begin(), y.end());
    if (ymax > 0.0) scale = 1.0 / ymax;
  }
  for (int i = 0; i < static_cast<int>(m.size()); ++i)
    g->SetPoint(i, 1000.0 * m[i], scale * y[i]);
  return g;
}

void DrawThreshold(double ymax)
{
  const double x = 1000.0 * kKKThreshold;
  TLine* line = new TLine(x, 6.0, x, ymax);
  line->SetLineStyle(2);
  line->SetLineColor(kGray + 2);
  line->SetLineWidth(2);
  line->Draw("same");

  TLatex* text = new TLatex(x + 2.0, 0.035 * ymax, "K#bar{K} threshold");
  text->SetTextColor(kGray + 2);
  text->SetTextSize(0.026);
  //text->Draw();
}

} // namespace FlatteResolution

void e90_resolution()
{
  using namespace FlatteResolution;

  gStyle->SetOptStat(0);
  gStyle->SetTitleSize(0.052, "XY");
  gStyle->SetLabelSize(0.042, "XY");
  gStyle->SetTitleOffset(1.05, "X");
  gStyle->SetTitleOffset(1.25, "Y");

  const Parameters p = SolveBuggCentral();
  if (!p.valid) {
    std::cerr << "Failed to solve Bugg-central Flatte parameters.\n";
    return;
  }

  const std::vector<double> masses = MakeMassGrid();
  const std::vector<double> yTrue = MakeTrueShape(p, masses);

  std::vector<std::vector<double>> shapes;
  std::vector<Metrics> metrics;
  for (double sigma : kSigmaMeV) {
    shapes.push_back(GaussianConvolution(masses, yTrue, sigma));
    metrics.push_back(GetMetrics(masses, shapes.back()));
  }

  std::cout << "\nBugg-central fixed pole: sqrt(s_pole) = "
            << kPoleReMeV << " " << kPoleImMeV << " i MeV\n"
            << "M_bare = " << 1000.0 * p.mBare << " MeV, "
            << "g_eta^2 = " << p.gEtaSq << " GeV^2, "
            << "g_KK^2 = " << p.gKKSq << " GeV^2\n\n"
            << "Gaussian mass resolution is quoted as sigma_M.\n"
            << "sigma_M [MeV]   peak [MeV]   FWHM [MeV]   peak height\n";

  for (std::size_t i = 0; i < kSigmaMeV.size(); ++i) {
    std::cout << std::fixed << std::setprecision(2)
              << std::setw(10) << kSigmaMeV[i] << "      "
              << std::setw(9) << metrics[i].peakMeV << "      "
              << std::setw(10) << metrics[i].fwhmMeV << "      "
              << std::setw(11) << metrics[i].maximum << "\n";
  }

  const int colors[] = {kBlack, TColor::GetColor("#7CFC00"), kRed + 1, kBlue+1};

  TCanvas* c = new TCanvas("cFlatteResolution",
                           "Flatte detector-resolution comparison", 1500, 650);
  c->Divide(2, 1, 0.01, 0.01);

  // ---------------- absolute relative spectra ----------------
  c->cd(1);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.14);
  gPad->SetTopMargin(0.10);
  gPad->SetRightMargin(0.04);

  std::vector<TGraph*> gAbs;
  double ymaxAbs = 0.0;
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    gAbs.push_back(MakeGraph(masses, shapes[i], false, Form("gAbs_%zu", i)));
    gAbs.back()->SetLineColor(colors[i]);
    gAbs.back()->SetLineStyle(1);
    gAbs.back()->SetLineWidth(2);
    ymaxAbs = std::max(ymaxAbs, metrics[i].maximum);
  }

  gAbs[0]->SetTitle("Bugg central pole: resolution-smeared d#sigma/dM");
  gAbs[0]->GetXaxis()->SetTitle("Mass [MeV]");
  gAbs[0]->GetYaxis()->SetTitle("d#sigma/dM [arb.]");
  gAbs[0]->GetXaxis()->SetLimits(955.0, 1020.0);
  gAbs[0]->SetMinimum(6.0);
  gAbs[0]->SetMaximum(18.0);
  gAbs[0]->Draw("AL");
  for (std::size_t i = 1; i < gAbs.size(); ++i) gAbs[i]->Draw("L same");
  //DrawThreshold(18.0);

  TLegend* leg1 = new TLegend(0.16, 0.18, 0.6, 0.5);
  leg1->SetTextSize(0.060);
  leg1->SetBorderSize(0);
  leg1->SetFillStyle(0);
  leg1->SetTextSize(0.027);
  for (std::size_t i = 0; i < gAbs.size(); ++i) {
    TString label = (kSigmaMeV[i] == 0.0)
      ? "Original"
      : Form("#sigma_{M} = %.0f MeV", kSigmaMeV[i]);
    leg1->AddEntry(gAbs[i], label, "l");
  }
  leg1->Draw();

  /*
  TLatex info;
  info.SetNDC();
  info.SetTextSize(0.034);
  info.DrawLatex(0.16, 0.85, "#sqrt{s_{pole}} = 989-40i MeV");
  info.DrawLatex(0.16, 0.80, "g^{2}_{K#bar{K}}/g^{2}_{#eta#pi} = 1.05");
  */

  // ---------------- normalized shape comparison ----------------
  c->cd(2);
  gPad->SetLeftMargin(0.13);
  gPad->SetBottomMargin(0.14);
  gPad->SetTopMargin(0.10);
  gPad->SetRightMargin(0.04);

  std::vector<TGraph*> gNorm;
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    gNorm.push_back(MakeGraph(masses, shapes[i], true, Form("gNorm_%zu", i)));
    gNorm.back()->SetLineColor(colors[i]);
    gNorm.back()->SetLineStyle(1);
    gNorm.back()->SetLineWidth(2);
  }

  gNorm[0]->SetTitle("Normalized shape comparison");
  gNorm[0]->GetXaxis()->SetTitle("M_{#eta#pi} [MeV]");
  gNorm[0]->GetYaxis()->SetTitle("(d#sigma/dM)/(d#sigma/dM)_{max}");
  gNorm[0]->GetXaxis()->SetLimits(950.0, 1020.0);
  gNorm[0]->SetMinimum(0.0);
  gNorm[0]->SetMaximum(1.12);
  gNorm[0]->Draw("AL");
  for (std::size_t i = 1; i < gNorm.size(); ++i) gNorm[i]->Draw("L same");
  DrawThreshold(1.12);

  TLegend* leg2 = new TLegend(0.16, 0.18, 0.54, 0.39);
  leg2->SetBorderSize(0);
  leg2->SetFillStyle(0);
  leg2->SetTextSize(0.025);
  for (std::size_t i = 0; i < gNorm.size(); ++i) {
    TString label;
    if (kSigmaMeV[i] == 0.0) {
      label = Form("true: peak %.1f, FWHM %.1f MeV",
                   metrics[i].peakMeV, metrics[i].fwhmMeV);
    } else {
      label = Form("#sigma_{M}=%.0f: peak %.1f, FWHM %.1f MeV",
                   kSigmaMeV[i], metrics[i].peakMeV, metrics[i].fwhmMeV);
    }
    leg2->AddEntry(gNorm[i], label, "l");
  }
  leg2->Draw();

  c->SaveAs("Flatte_Bugg_resolution.pdf");
  //c->SaveAs("Flatte_Bugg_resolution.png");
}
