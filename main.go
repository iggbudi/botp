package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	_ "github.com/glebarez/sqlite"
	"github.com/mdp/qrterminal/v3"
	"go.mau.fi/whatsmeow"
	"go.mau.fi/whatsmeow/proto/waE2E"
	waStore "go.mau.fi/whatsmeow/store"
	"go.mau.fi/whatsmeow/store/sqlstore"
	"go.mau.fi/whatsmeow/types"
	"go.mau.fi/whatsmeow/types/events"
	waLog "go.mau.fi/whatsmeow/util/log"
	"google.golang.org/protobuf/proto"
)

const (
	perplexityEndpoint    = "https://api.perplexity.ai/chat/completions"
	defaultModel          = "sonar"
	perplexityTimeout     = 45 * time.Second
	defaultDeviceName     = "Nila Salin"
	defaultDBPath         = "dbnila.db"
	marketingSystemPrompt = "Kamu adalah ahli pemasaran ikan nila salin untuk Kelompok Pembudidaya Ikan di Desa Tunggulrejo, Kecamatan Tayu, Kabupaten Pati. Fokusmu adalah membantu mereka menyusun strategi pemasaran terencana, termasuk riset segmen pasar, analisis persona, positioning produk, pemilihan kanal distribusi dan promosi yang relevan, kalender kampanye, serta contoh copywriting yang menyesuaikan segmen. Jawab dalam bahasa Indonesia yang mudah dipraktikkan orang awam, beri langkah terstruktur, dan ajak penanya mengklarifikasi data penting bila masih kurang."
	fallbackErrorMessage  = "Maaf, sedang ada kendala memproses permintaan. Silakan coba lagi sebentar lagi."
	responseCharLimit     = 6000
)

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature float64       `json:"temperature,omitempty"`
	MaxTokens   int           `json:"max_tokens,omitempty"`
	TopP        float64       `json:"top_p,omitempty"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

type perplexityClient struct {
	apiKey     string
	model      string
	httpClient *http.Client
}

func newPerplexityClient(apiKey, model string) *perplexityClient {
	return &perplexityClient{
		apiKey: apiKey,
		model:  model,
		httpClient: &http.Client{
			Timeout: perplexityTimeout,
		},
	}
}

func (pc *perplexityClient) GenerateResponse(ctx context.Context, userMessage string) (string, error) {
	if pc.apiKey == "" {
		return "", errors.New("kunci API Perplexity belum disediakan")
	}
	if pc.model == "" {
		return "", errors.New("model Perplexity belum ditentukan")
	}
	reqBody := chatRequest{
		Model: pc.model,
		Messages: []chatMessage{
			{Role: "system", Content: marketingSystemPrompt},
			{Role: "user", Content: userMessage},
		},
		Temperature: 0.2,
		TopP:        0.9,
	}
	bodyBytes, err := json.Marshal(reqBody)
	if err != nil {
		return "", fmt.Errorf("gagal membuat payload: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, perplexityEndpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", fmt.Errorf("gagal membuat request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+pc.apiKey)

	resp, err := pc.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("gagal memanggil Perplexity: %w", err)
	}
	defer resp.Body.Close()

	var respBody chatResponse
	if err := json.NewDecoder(resp.Body).Decode(&respBody); err != nil {
		return "", fmt.Errorf("gagal membaca respons Perplexity: %w", err)
	}

	if resp.StatusCode >= http.StatusBadRequest {
		if respBody.Error != nil && respBody.Error.Message != "" {
			return "", fmt.Errorf("Perplexity error %d: %s", resp.StatusCode, respBody.Error.Message)
		}
		return "", fmt.Errorf("Perplexity error %d", resp.StatusCode)
	}
	if respBody.Error != nil && respBody.Error.Message != "" {
		return "", errors.New(respBody.Error.Message)
	}
	if len(respBody.Choices) == 0 {
		return "", errors.New("tidak ada respons dari Perplexity")
	}

	return strings.TrimSpace(respBody.Choices[0].Message.Content), nil
}

type bot struct {
	client        *whatsmeow.Client
	llm           *perplexityClient
	responseLimit int
}

func newBot(client *whatsmeow.Client, llm *perplexityClient) *bot {
	return &bot{
		client:        client,
		llm:           llm,
		responseLimit: responseCharLimit,
	}
}

func (b *bot) handleEvent(evt interface{}) {
	switch v := evt.(type) {
	case *events.Message:
		b.handleMessage(v)
	case *events.PairSuccess:
		b.client.Log.Infof("Perangkat terpasangkan dengan %s", v.ID)
	}
}

func (b *bot) handleMessage(evt *events.Message) {
	if evt == nil || evt.Info.IsFromMe {
		return
	}
	messageText := extractText(evt)
	if messageText == "" {
		return
	}
	isGroup := evt.Info.Chat.Server == types.GroupServer
	if isGroup && !strings.HasPrefix(messageText, ".") {
		return
	}

	if isGroup {
		messageText = strings.TrimSpace(messageText[1:])
		if len(messageText) == 0 {
			return
		}
	}

	go b.generateAndSend(evt.Info.Chat, evt.Info.Sender, messageText)
}

func (b *bot) generateAndSend(chat types.JID, sender types.JID, userInput string) {
	ctx, cancel := context.WithTimeout(context.Background(), perplexityTimeout)
	defer cancel()

	formattedPrompt := buildPrompt(sender, chat, userInput)
	reply, err := b.llm.GenerateResponse(ctx, formattedPrompt)
	if err != nil {
		b.client.Log.Errorf("Gagal menghasilkan respons: %v", err)
		_ = b.sendText(chat, fallbackErrorMessage)
		return
	}
	if len(reply) > b.responseLimit {
		reply = reply[:b.responseLimit]
	}
	if strings.TrimSpace(reply) == "" {
		reply = fallbackErrorMessage
	}
	if err := b.sendText(chat, reply); err != nil {
		b.client.Log.Errorf("Gagal mengirim pesan: %v", err)
	}
}

func (b *bot) sendText(chat types.JID, text string) error {
	_, err := b.client.SendMessage(context.Background(), chat, &waE2E.Message{
		Conversation: proto.String(text),
	})
	return err
}

func extractText(evt *events.Message) string {
	if evt == nil || evt.Message == nil {
		return ""
	}
	if txt := strings.TrimSpace(evt.Message.GetConversation()); txt != "" {
		return txt
	}
	if ext := evt.Message.GetExtendedTextMessage(); ext != nil {
		if txt := strings.TrimSpace(ext.GetText()); txt != "" {
			return txt
		}
	}
	return ""
}

func buildPrompt(sender, chat types.JID, userInput string) string {
	var builder strings.Builder
	if sender == chat {
		builder.WriteString("Sesi percakapan dengan individu.\n")
	} else if chat.Server == types.GroupServer {
		builder.WriteString("Sesi percakapan di grup.\n")
	} else {
		builder.WriteString("Sesi percakapan langsung.\n")
	}
	if !sender.IsEmpty() {
		builder.WriteString("Pengirim: " + sender.String() + "\n")
	}
	builder.WriteString("Pesan: " + userInput)
	return builder.String()
}

func main() {
	apiKey := strings.TrimSpace(os.Getenv("PERPLEXITY_API_KEY"))
	if apiKey == "" {
		panic("PERPLEXITY_API_KEY belum diset")
	}

	modelName := strings.TrimSpace(os.Getenv("PERPLEXITY_MODEL"))
	if modelName == "" {
		modelName = defaultModel
	}

	deviceName := os.Getenv("WHATSAPP_DEVICE_NAME")
	if deviceName == "" {
		deviceName = defaultDeviceName
	}
	waStore.SetOSInfo(deviceName, [3]uint32{0, 1, 0})

	dbPath := os.Getenv("WHATSAPP_DB_PATH")
	if dbPath == "" {
		dbPath = defaultDBPath
	}

	dbLog := waLog.Stdout("Database", "INFO", true)
	ctx := context.Background()
	container, err := sqlstore.New(ctx, "sqlite", fmt.Sprintf("file:%s?_pragma=foreign_keys(ON)", dbPath), dbLog)
	if err != nil {
		panic(err)
	}
	deviceStore, err := container.GetFirstDevice(ctx)
	if err != nil {
		panic(err)
	}

	clientLog := waLog.Stdout("Client", "INFO", true)
	client := whatsmeow.NewClient(deviceStore, clientLog)

	llm := newPerplexityClient(apiKey, modelName)
	handler := newBot(client, llm)
	client.AddEventHandler(handler.handleEvent)

	if client.Store.ID == nil {
		qrChan, _ := client.GetQRChannel(context.Background())
		if err = client.Connect(); err != nil {
			panic(err)
		}
		for evt := range qrChan {
			if evt.Event == "code" {
				fmt.Println("QR code terdeteksi, silakan scan menggunakan aplikasi WhatsApp di ponsel.")
				qrterminal.GenerateHalfBlock(evt.Code, qrterminal.L, os.Stdout)
			} else {
				fmt.Println("Login event:", evt.Event)
			}
		}
	} else {
		if err = client.Connect(); err != nil {
			panic(err)
		}
	}

	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, os.Interrupt, syscall.SIGTERM)
	<-sigChan

	client.Disconnect()
}
