package main

import (
	"main/common"
	"main/peerclient"
	"main/rpc"
	"main/services"
	"os"
	"fmt"

	log "github.com/sirupsen/logrus"
)

func init() {
	common.Parser()  // parse cmdline and config
	services.Start() // cache services
	rpc.Start()      // rpc init for client to request
	// distkv.Start()   // distributed etcd kv, indicate samples cached in which node
	peerclient.Build() // build clients of other servers on each server
}

func checkAndDeleteFile(fileName string) error {
	// 幂等删除：多 server 同时启动时共享同一个 flag 文件，可能出现
	// "Stat 存在 → Remove 时已被他人删除" 的竞态；忽略 not-exist 即可，不视为致命错误。
	err := os.Remove(fileName)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	if err == nil {
		fmt.Printf("Deleted file: %s\n", fileName)
	}
	return nil
}

func main() {
	log.Info("[dist_feat_cache_server.go] server run succeeded. √")
	log.Infoln("服务端启动完成. √")
	fileName := "server_done.txt"
	err := checkAndDeleteFile(fileName)
	if err != nil {
		fmt.Println("Error deleting file:", err)
		return
	}
	file, err := os.Create(fileName)
	if err!= nil{
		fmt.Println("Error creating file:", err)
		return
	}
	defer file.Close()
	fmt.Println("File", fileName, "created successfully.")
	done := make(chan bool)
	<-done
}
