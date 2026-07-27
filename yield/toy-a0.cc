#include <TCanvas.h>
#include <TH1D.h>
#include <TH2D.h>
#include <TLorentzVector.h>
#include <TGenPhaseSpace.h>
#include <TRandom3.h>
#include <TLegend.h>
#include <TStyle.h>
#include <TLine.h>
#include <TMath.h>

void toy_a0()
{
    gStyle->SetOptStat(0);

    //-----------------------------
    // constants
    //-----------------------------

    const double mpi   = 0.13957;
    const double mp    = 0.93827;
    const double meta  = 0.54786;

    const double ma0   = 0.980;
    const double wa0   = 0.075;

    const double Pbeam = 1.80;

    const double Pcut = 1.15;
    const double thetaCutMin = 2.0;
    const double thetaCutMax = 7.0;

    const int Nevent = 200000;

    //-----------------------------

    TLorentzVector beam(0,0,Pbeam,
        sqrt(Pbeam*Pbeam+mpi*mpi));

    TLorentzVector target(0,0,0,mp);

    TLorentzVector CMS = beam+target;

    //-----------------------------

    TH1D *hMassAll =
        new TH1D("hMassAll",";M_{#eta#pi} [GeV/c^{2}];Counts",120,0.7,1.3);

    TH1D *hMassCut =
        new TH1D("hMassCut",";M_{#eta#pi};Counts",120,0.7,1.3);

    TH1D *hSig =
        new TH1D("hSig","",120,0.7,1.3);

    TH1D *hBkg =
        new TH1D("hBkg","",120,0.7,1.3);

    TH1D *hPSig =
        new TH1D("hPSig",";Proton momentum [GeV/c];Counts",100,0,2);

    TH1D *hPBkg =
        new TH1D("hPBkg","",100,0,2);

    TH1D *hThetaSig =
        new TH1D("hThetaSig",";Proton #theta [deg];Counts",100,0,40);

    TH1D *hThetaBkg =
        new TH1D("hThetaBkg","",100,0,40);

    TH2D *h2Sig =
        new TH2D("h2Sig",
        ";M_{#eta#pi};P_{p} [GeV/c]",
        80,0.7,1.3,
        80,0,2);

    TH2D *h2Bkg =
        new TH2D("h2Bkg",
        ";M_{#eta#pi};P_{p}",
        80,0.7,1.3,
        80,0,2);

    TH1D *hCosA0CM =
        new TH1D("hCosA0CM",
        ";cos#theta_{a_{0}}^{CM};Signal events",
        50,-1,1);

    //-----------------------------

    TRandom3 rnd(0);

    TGenPhaseSpace event;
    TGenPhaseSpace decay;

    //-----------------------------

    for(int i=0;i<Nevent;i++){

      bool signal = rnd.Uniform()<0.25;

        TLorentzVector *eta;
        TLorentzVector *pip;
        TLorentzVector *proton;
        TLorentzVector protonSignal;

        //--------------------------------------------------
        // Signal
        //--------------------------------------------------

        if(signal){

            double m;

            do{
                m = rnd.BreitWigner(ma0,wa0);
            }while(m<meta+mpi || m>1.20);

            // Explicit isotropic two-body production in the CM frame:
            // dN/d(cos(theta_CM)) = constant.
            const double s = CMS.M2();
            const double lambda =
                (s-(m+mp)*(m+mp))*(s-(m-mp)*(m-mp));
            if(lambda <= 0.)
                continue;

            const double pCM = sqrt(lambda)/(2.*CMS.M());
            const double cosThetaCM = rnd.Uniform(-1.,1.);
            const double sinThetaCM = sqrt(1.-cosThetaCM*cosThetaCM);
            const double phiCM = rnd.Uniform(0.,2.*TMath::Pi());

            const TVector3 pA0CM(
                pCM*sinThetaCM*cos(phiCM),
                pCM*sinThetaCM*sin(phiCM),
                pCM*cosThetaCM);

            TLorentzVector a0(
                pA0CM,sqrt(pCM*pCM+m*m));
            protonSignal.SetPxPyPzE(
                -pA0CM.X(),-pA0CM.Y(),-pA0CM.Z(),
                sqrt(pCM*pCM+mp*mp));

            // Transform the generated CM four-vectors back to the lab frame.
            const TVector3 boostToLab = CMS.BoostVector();
            a0.Boost(boostToLab);
            protonSignal.Boost(boostToLab);
            proton = &protonSignal;
            hCosA0CM->Fill(cosThetaCM);

            Double_t dm[2]={meta,mpi};

            decay.SetDecay(a0,2,dm);
            decay.Generate();

            eta = decay.GetDecay(0);
            pip = decay.GetDecay(1);
        }

        //--------------------------------------------------
        // Background
        //--------------------------------------------------

        else{

            Double_t masses[3]={meta,mpi,mp};

            if(!event.SetDecay(CMS,3,masses))
                continue;

            event.Generate();

            eta = event.GetDecay(0);
            pip = event.GetDecay(1);
            proton = event.GetDecay(2);
        }

        //--------------------------------------

        double mass =
            (*eta+*pip).M();

        double P =
            proton->P();

        double theta =
            proton->Theta()*180./TMath::Pi();

        //--------------------------------------

        hMassAll->Fill(mass);

        if(signal){

            hSig->Fill(mass);
            hPSig->Fill(P);
            hThetaSig->Fill(theta);
            h2Sig->Fill(mass,P);

        }else{

            hBkg->Fill(mass);
            hPBkg->Fill(P);
            hThetaBkg->Fill(theta);
            h2Bkg->Fill(mass,P);

        }

        //--------------------------------------

        if(P >= Pcut &&
           theta >= thetaCutMin && theta <= thetaCutMax)
            hMassCut->Fill(mass);

    }

    //------------------------------------------------------------
    // Draw
    //------------------------------------------------------------

    TCanvas *c=new TCanvas("c","Toy MC",1600,900);

    c->Divide(3,2);

    //----------------

    c->cd(1);

    hMassAll->SetLineWidth(2);

    hMassCut->SetLineColor(kRed);
    hMassCut->SetLineWidth(2);

    hMassAll->Draw();
    hMassCut->Draw("same");

    auto leg1=new TLegend(.55,.72,.88,.88);
    leg1->AddEntry(hMassAll,"All","l");
    leg1->AddEntry(hMassCut,"Acceptance","l");
    leg1->Draw();

    //----------------

    c->cd(2);

    hSig->SetLineColor(kBlue);
    hBkg->SetLineColor(kRed);

    hSig->Draw();
    hBkg->Draw("same");

    auto leg2=new TLegend(.55,.72,.88,.88);
    leg2->AddEntry(hSig,"Signal","l");
    leg2->AddEntry(hBkg,"Background","l");
    leg2->Draw();

    //----------------

    c->cd(3);

    hPSig->SetLineColor(kBlue);
    hPBkg->SetLineColor(kRed);

    hPSig->Draw();
    hPBkg->Draw("same");

    TLine *L1=new TLine(Pcut,0,Pcut,hPSig->GetMaximum()*1.1);
    L1->SetLineStyle(2);
    L1->Draw();

    //----------------

    c->cd(4);

    hThetaSig->SetLineColor(kBlue);
    hThetaBkg->SetLineColor(kRed);

    hThetaSig->Draw();
    hThetaBkg->Draw("same");

    TLine *L2=new TLine(thetaCutMin,0,
                        thetaCutMin,hThetaSig->GetMaximum()*1.1);
    L2->SetLineStyle(2);
    L2->Draw();

    TLine *L3=new TLine(thetaCutMax,0,
                        thetaCutMax,hThetaSig->GetMaximum()*1.1);
    L3->SetLineStyle(2);
    L3->Draw();

    //----------------

    c->cd(5);

    h2Sig->Draw("colz");

    //----------------

    c->cd(6);

    h2Bkg->Draw("colz");

    TCanvas *cAngle = new TCanvas("cAngle","CM generation check",700,500);
    hCosA0CM->SetMinimum(0.);
    hCosA0CM->Draw("E1");
}
